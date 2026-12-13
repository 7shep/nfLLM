"""Tools the LLM can call: play recommendation and win probability, with strict arg checks.

Every call goes through call_tool(), which validates arguments and never raises. Errors come back
as {"error": "..."} with a message the model can use to fix its next call.
"""
import json
import re

import fb

SITUATION_PROPS = {
    "down": {"type": "integer", "description": "Down, 1 to 4."},
    "distance": {
        "type": "integer",
        "description": "Yards to go for a first down, 1 to 99. In a goal-to-go situation "
                       "(\"4th and goal from their 3\") distance equals yard_line.",
    },
    "field_side": {
        "type": "string",
        "enum": ["own", "opp"],
        "description": "own = the ball is on the offense's own half (\"our own 20\"); "
                       "opp = on the opponent's half (\"their 35\"). Use own for midfield.",
    },
    "yard_line": {
        "type": "integer",
        "description": "Yard line as the announcer says it, 1 to 50. 50 is midfield.",
    },
    "quarter": {"type": "integer", "description": "Quarter 1 to 4, or 5 for overtime."},
    "clock": {
        "type": "string",
        "description": "Time left in the quarter as M:SS, e.g. \"0:45\" or \"10:00\".",
    },
    "score_diff": {
        "type": "integer",
        "description": "Offense points minus defense points. Negative when trailing, 0 when tied.",
    },
    "timeouts": {"type": "integer", "description": "Offense timeouts left, 0 to 3. Default 3."},
    "opp_timeouts": {"type": "integer", "description": "Defense timeouts left, 0 to 3. Default 3."},
}
REQUIRED = ["down", "distance", "field_side", "yard_line", "quarter", "clock", "score_diff"]
CORE = ["down", "distance", "field_side", "yard_line"]  # the rest fall back to apply_defaults()


def _tool(name, description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": SITUATION_PROPS,
                "required": REQUIRED,
            },
        },
    }


TOOLS = [
    _tool("recommend_play",
          "Rank the legal play calls (run, pass, field goal, punt) for an NFL offense in a "
          "situation by expected win-probability added. Use for any question about what to "
          "call, whether to go for it, punt or kick."),
    _tool("win_probability",
          "Return the offense's current win probability in a situation. Use only when asked "
          "for the win chance, not for which play to call."),
]


class ArgError(ValueError):
    """fix: argument values that would make the call valid, when the right fix is clear."""
    def __init__(self, msg, fix=None):
        super().__init__(msg)
        self.fix = fix


def apply_defaults(args):
    """Fill a missing quarter, clock or score_diff the way the system prompt says to assume them.

    The schema still lists them as required (the fine-tune was trained on it), but a call that
    leaves them out now runs on the assumed values instead of failing. Returns (args, assumed).
    """
    a = dict(args)
    assumed = []
    if "quarter" not in args:
        a["quarter"] = 4 if "clock" in args else 2
        assumed.append("quarter")
    if "clock" not in args:
        a["clock"] = "7:30" if "quarter" in args else "10:00"
        assumed.append("clock")
    if "score_diff" not in args:
        a["score_diff"] = 0
        assumed.append("score_diff")
    return a, assumed


def to_yardline_100(field_side, yard_line):
    """Convert the spoken field position to yards from the opponent's end zone."""
    if yard_line == 50:
        return 50
    return 100 - yard_line if field_side == "own" else yard_line


def _int(name, v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ArgError(f"'{name}' must be a whole number written as a JSON integer (not a string), got {v!r}")
    if not lo <= v <= hi:
        raise ArgError(f"'{name}' must be from {lo} to {hi}, got {v}")
    return v


def _clock_secs(v):
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", v) if isinstance(v, str) else None
    if not m or int(m.group(2)) > 59:
        raise ArgError(f"'clock' must be M:SS time left in the quarter, like \"0:45\" or \"10:00\", got {v!r}")
    secs = int(m.group(1)) * 60 + int(m.group(2))
    if secs > 900:
        mins = int(m.group(1))
        if m.group(2) == "00" and mins < 60:  # "40 seconds" written as "40:00"
            raise ArgError(f"'clock' cannot be more than 15:00 (a quarter is 15 minutes), got {v!r}; "
                           f"if the user meant {mins} seconds, use \"0:{mins:02d}\"", {"clock": f"0:{mins:02d}"})
        raise ArgError(f"'clock' cannot be more than 15:00 (a quarter is 15 minutes), got {v!r}")
    return secs


def _validate(args, allowed):
    if not isinstance(args, dict):
        raise ArgError("arguments must be a JSON object of named values")
    extra = sorted(set(args) - set(allowed))
    if extra:
        raise ArgError(f"unknown argument(s) {', '.join(extra)}; allowed: {', '.join(allowed)}")
    for name in CORE:
        if name not in args:
            raise ArgError(f"missing required argument '{name}'; add it if the user gave it, "
                           f"otherwise ask the user for it")
    args, assumed = apply_defaults(args)
    s = {}
    s["down"] = _int("down", args["down"], 1, 4)
    s["field_side"] = args["field_side"]
    if s["field_side"] not in ("own", "opp"):
        raise ArgError(f"'field_side' must be \"own\" or \"opp\", got {s['field_side']!r}")
    yl = args["yard_line"]
    s["yard_line"] = _int("yard_line", yl, 1, 50)
    s["yardline_100"] = to_yardline_100(s["field_side"], s["yard_line"])
    s["distance"] = _int("distance", args["distance"], 1, 99)
    if s["distance"] > s["yardline_100"]:
        raise ArgError(
            f"'distance' {s['distance']} is more than the {s['yardline_100']} yards to the goal line; "
            f"in a goal-to-go situation set distance to the yard line ({s['yard_line']})",
            {"distance": s["yardline_100"]})
    s["quarter"] = _int("quarter", args["quarter"], 1, 5)
    s["clock"] = args["clock"]
    _clock_secs(s["clock"])
    s["score_diff"] = _int("score_diff", args["score_diff"], -99, 99)
    s["timeouts"] = _int("timeouts", args.get("timeouts", 3), 0, 3)
    s["opp_timeouts"] = _int("opp_timeouts", args.get("opp_timeouts", 3), 0, 3)
    s["assumed"] = assumed
    return s


def _state(s):
    return fb.make_state(s["down"], s["distance"], s["yardline_100"], s["clock"], s["quarter"],
                         s["score_diff"], s["timeouts"], s["opp_timeouts"])


def _unit(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def describe(s):
    """Plain-words echo of the situation, so the model can check the conversion."""
    if s["yardline_100"] > 50:
        spot = f"our own {s['yard_line']}"
    elif s["yard_line"] == 50:
        spot = "midfield (the 50)"
    else:
        spot = f"the opponent's {s['yard_line']}"
    ordinal = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}[s["down"]]
    goal = s["distance"] == s["yardline_100"] and s["yardline_100"] <= 10
    dd = f"{ordinal} and goal" if goal else f"{ordinal} and {s['distance']}"
    qtr = "overtime" if s["quarter"] == 5 else f"Q{s['quarter']}"
    d = s["score_diff"]
    score = "tied" if d == 0 else (f"offense up {d}" if d > 0 else f"offense down {-d}")
    tos = []
    if s["timeouts"] != 3:
        tos.append(f"offense has {_unit(s['timeouts'], 'timeout')}")
    if s["opp_timeouts"] != 3:
        tos.append(f"defense has {_unit(s['opp_timeouts'], 'timeout')}")
    return f"{dd} from {spot}, {s['clock']} left in {qtr}, {score}" + "".join(f", {t}" for t in tos)


def _assumed(s):
    """Plain words for each value the tool assumed, so the answer can say "Assuming ..."."""
    words = {"quarter": f"Q{s['quarter']}", "clock": f"{s['clock']} left in the quarter",
             "score_diff": "a tied game"}
    return {"assumed": [words[k] for k in s["assumed"]]} if s["assumed"] else {}


def _recommend(s):
    state = _state(s)
    base = fb.wp(state)
    ranking = []
    for i, r in enumerate(fb.recommend(state), 1):
        ranking.append({
            "rank": i,
            "play": fb.pretty(r["action"]),
            "win_prob_added_pct": round(r["wp_added"] * 100, 1),
            "success_pct": None if r["p_success"] is None else round(r["p_success"] * 100, 1),
        })
    return {
        "situation": describe(s),
        **_assumed(s),
        "win_prob_now_pct": round(base * 100, 1),
        "top_3": ranking[:3],
        "ranking": ranking,
    }


def _win_probability(s):
    return {"situation": describe(s), **_assumed(s), "win_prob_pct": round(fb.wp(_state(s)) * 100, 1)}


IMPLS = {"recommend_play": _recommend, "win_probability": _win_probability}


def call_tool(name, args):
    """Run a tool by name. Never raises; bad input comes back as {"error": "..."}."""
    try:
        if name not in IMPLS:
            return {"error": f"unknown tool '{name}'; available tools: {', '.join(IMPLS)}"}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return {"error": "arguments must be a JSON object, but the text given was not valid JSON"}
        return IMPLS[name](_validate(args, SITUATION_PROPS))
    except ArgError as e:
        # Small models tend to drop the bad argument on retry instead of fixing it; spell out the call.
        if e.fix and isinstance(args, dict):
            return {"error": f"{e} Call {name} again with exactly these arguments: "
                             f"{json.dumps({**args, **e.fix})}"}
        msg = str(e)  # yard_line over 50 is left bare: hints there made the model guess or loop (evals)
        if isinstance(args, dict) and not msg.startswith(("missing", "unknown", "'yard_line'")):
            msg += ". Keep every other argument the same and change only that one."
        return {"error": msg}
    except Exception as e:  # never let a tool crash the agent loop
        return {"error": f"tool failed internally ({type(e).__name__}: {e})"}
