"""Build synthetic SFT chats for the play-calling model.

    .venv\\Scripts\\python train/make_sft.py            # 2000 chats
    .venv\\Scripts\\python train/make_sft.py --n 300

Writes data/sft/train.jsonl and data/sft/val.jsonl. Every tool message is
json.dumps(tools.call_tool(name, args)), so training targets are what the harness
returns at inference. Uses SYSTEM_PROMPT and TOOLS verbatim.
"""
import argparse
import itertools
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from prompts import SYSTEM_PROMPT  # noqa: E402
from tools import TOOLS, call_tool  # noqa: E402
from evals import make_cases  # noqa: E402

SEED = 1729  # evals use 20261212, so the two sets never share a random stream
VAL_FRACTION = 0.05
GOAL_SHARE = 0.30  # of situational chats; the spec asks for >= 25%
KIND_WEIGHTS = [
    ("situational", 0.50), ("assume", 0.12), ("missing", 0.12), ("clarify", 0.06),
    ("error_recovery", 0.10), ("winprob", 0.05), ("multi_question", 0.05),
]
KINDS = [k for k, _ in KIND_WEIGHTS]
ERROR_SUBTYPES = ["own_yard_line", "clock_swap", "goal_distance"]
REC, WP = "recommend_play", "win_probability"
ARG_KEYS = ["down", "distance", "field_side", "yard_line", "quarter", "clock", "score_diff"]
OUT_DIR = os.path.join(ROOT, "data", "sft")

ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
ORD_WORD = {1: "first", 2: "second", 3: "third", 4: "fourth"}

# ---- phrasing -----------------------------------------------------------------

SIT_TEMPLATES = [
    "{HEAD}, {SC}, {CLK} {QTR}. {ASK}",
    "{HEAD_CAP}. {SC_CAP}, {CLK} {QTR}. {ASK}",
    "{QTR_CAP}, {CLK}: {HEAD}, {SC}. {ASK}",
    "Spot check: {HEAD}; {SC}; {CLK} {QTR}. {ASK}",
    "{SC_CAP} and {CLK} {QTR}. {HEAD_CAP}. {ASK}",
    "Quick one: {HEAD}, {SC}, {CLK} {QTR}. {ASK}",
    "We're {HEAD}, {SC}, with {CLK} {QTR}. {ASK}",
    "{HEAD}. {CLK_CAP} {QTR}, {SC}. {ASK}",
    "Situation: {HEAD}, {SC}, {CLK} {QTR}. {ASK}",
    "{HEAD}, {QTR}, {CLK}, {SC}. {ASK}",
    "{HEAD} ({SC}), {CLK} {QTR}. {ASK}",
]
SIT_ASKS = [
    "What do we run?", "Your call?", "Go for it, punt, or kick?",
    "Which play gives us the best shot?", "Best option here?", "What should the offense call?",
]
WP_TEMPLATES = [
    "Win chance check: {HEAD}, {SC}, {CLK} {QTR}. What are our odds?",
    "{HEAD}, {SC}, {CLK} {QTR}. How likely are we to win from here?",
    "Just the win probability, please: {HEAD}, {SC}, {CLK} {QTR}.",
    "How much win probability do we have? {HEAD}, {SC}, {CLK} {QTR}.",
    "{HEAD_CAP}, {SC}, {CLK} {QTR}. Win odds only, no play call needed.",
    "Odds of winning {HEAD}? {SC}, {CLK} {QTR}.",
]
MISSING_CLOSERS = ["Your call?", "What do we run?", "Thoughts on the call?", "What do we do here?"]
ANS_TEMPLATES = [
    "{play}. It adds {added} to our win probability, from {now} now. {why}",
    "Call: {play}. Win probability added is {added}, and our current win probability is {now}. {why}",
    "I'd go with {play}: {added} win probability added, starting from {now}. {why}",
    "Top play is {play}. It adds {added} to win probability (we're at {now} now). {why}",
    "Go with {play}. Win probability added: {added}; current win probability: {now}. {why}",
    "{play} ranks first. It adds {added} to our win chance, which sits at {now} right now. {why}",
    "Our win chance is {now} right now. {play} adds the most, at {added}. {why}",
]
WP_ANS_TEMPLATES = [
    "Our win probability in that spot is {p}%.",
    "We're at {p}% to win from there.",
    "That situation gives us a {p}% win probability.",
    "Win probability: {p}%.",
    "From there, our chance to win is {p}%.",
    "The model puts our win chance at {p}% from this spot.",
]
# Loose time wording: the clock is time left in the half (quarter 2) or the game (quarter 4).
HALF_PHRASES = ["in the half", "before the half", "before halftime", "until halftime", "in the first half"]
GAME_PHRASES = ["in the game", "in regulation"]
LOOSE_SHARE = 0.25  # of chats whose template pairs clock and quarter and whose quarter is 2 or 4
TIMEOUT_SHARE = 0.15  # of situational and winprob chats; the rest omit the timeouts args
NUM_WORD = {1: "one", 2: "two", 3: "three"}
MISSING_NAMES = {"down": "down", "distance": "yards to go", "field": "field position",
                 "score": "score", "time": "quarter and time left"}
DDF = ("down", "distance", "field")  # the facts a question may ask for
# Score/clock/quarter left out of an assume chat. The defaults are applied to the tool args.
ASSUME_OMIT_CHOICES = [
    ("score",), ("score", "clock"), ("score", "quarter"), ("score", "clock", "quarter"),
    ("clock",), ("quarter",), ("clock", "quarter"),
]


def _cap(t):
    return t[:1].upper() + t[1:]


def _unit(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def _args(d):
    return {k: d[k] for k in ARG_KEYS}


def time_score(rng):
    quarter = 5 if rng.random() < 0.04 else rng.randint(1, 4)
    total = rng.randint(1, 600 if quarter == 5 else 899)  # overtime clock is at most 10:00
    return {"quarter": quarter, "clock": f"{total // 60}:{total % 60:02d}",
            "score_diff": rng.randint(-21, 21)}


def random_situation(rng):
    """Non-goal situation. Rejects spots that would read as goal-to-go."""
    while True:
        down = rng.randint(1, 4)
        distance = 10 if down == 1 and rng.random() < 0.6 else rng.randint(1, 15)
        r = rng.random()
        if r < 0.04:
            side, yl = "own", 50
        else:
            side, yl = ("own" if r < 0.52 else "opp"), rng.randint(1, 49)
        yl100 = 50 if yl == 50 else (100 - yl if side == "own" else yl)
        if distance >= yl100:  # equal to the yards to goal would read as goal-to-go
            continue
        s = {"down": down, "distance": distance, "field_side": side, "yard_line": yl}
        s.update(time_score(rng))
        return _args(s)


def goal_situation(rng, down, yl):
    """Goal-to-go: opponent side, distance equals the yard line."""
    s = {"down": down, "distance": yl, "field_side": "opp", "yard_line": yl}
    s.update(time_score(rng))
    return _args(s)


def down_phrase(rng, s):
    d, dist = s["down"], s["distance"]
    opts = [f"{ORD[d]} and {dist}", f"{ORD[d]} & {dist}", f"{ORD[d]} and {dist} to go",
            f"{ORD[d]} down, {dist} to go"]
    if d == 1:
        opts.append(f"first and {dist}")
        if dist == 10:
            opts.append("first and ten")
    return rng.choice(opts)


def field_phrase(rng, s):
    side, yl = s["field_side"], s["yard_line"]
    if yl == 50:
        return rng.choice(["at midfield", "on the 50", "our own 50", "midfield"])
    if side == "own":
        return rng.choice([f"on our own {yl}", f"from our own {yl}", f"at our {yl}", f"own {yl}",
                           f"minus-{yl}"])
    return rng.choice([f"on their {yl}", f"at the opponent's {yl}", f"from their {yl}",
                       f"plus-{yl}", f"their {yl}"])


def goal_head(rng, s):
    """Goal-to-go heads already carry the down and the field position."""
    d, y = s["down"], s["yard_line"]
    dn = ORD_WORD[d] if d == 1 and rng.random() < 0.5 else ORD[d]
    return rng.choice([
        f"{dn} and goal from their {y}",
        f"{dn} & goal from their {y}",
        f"{dn} and goal at the {y}",
        f"{dn} and goal on the {y}",
        f"{dn} and goal from the opponent's {y}",
        f"{ORD[d]} down, goal to go at the {y}",
        f"{ORD[d]} down, goal to go from their {y}",
    ])


def plain_head(rng, s):
    dd, fp = down_phrase(rng, s), field_phrase(rng, s)
    return rng.choice([f"{dd} {fp}", f"{dd}, {fp}", f"{fp}, {dd}"])


def score_phrase(rng, s, avoid_down=False):
    d = s["score_diff"]
    if d == 0:
        return rng.choice(["tied", "even game", "the score is tied"])
    if d > 0:
        def_pts = rng.randint(0, 35)
        opts = [f"up {d}", f"leading by {d}", f"ahead by {d}", f"leading {def_pts + d}-{def_pts}"]
    else:
        n = -d
        def_pts = n + rng.randint(0, 30)
        opts = [f"trailing by {n}", f"behind {def_pts - n}-{def_pts}"]
        if not avoid_down:
            opts.append(f"down {n}")
    return rng.choice(opts)


def clock_phrase(rng, s):
    m, sec = (int(x) for x in s["clock"].split(":"))
    opts = [f"{m}:{sec:02d} left", f"{m}:{sec:02d} on the clock", f"{m}:{sec:02d} to go"]
    if m == 0:
        opts += [f"{_unit(sec, 'second')} left", f":{sec:02d} left"]
    elif sec == 0:
        opts.append(f"{_unit(m, 'minute')} left")
        if m == 2:
            opts.append("two-minute warning")
    else:
        opts.append(f"{_unit(m, 'minute')} and {_unit(sec, 'second')} left")
    return rng.choice(opts)


def quarter_phrase(rng, s, loose=False):
    q = s["quarter"]
    if loose and q in (2, 4):
        return rng.choice(HALF_PHRASES if q == 2 else GAME_PHRASES)
    if q == 5:
        return rng.choice(["in OT", "in overtime"])
    return rng.choice([f"in Q{q}", f"in the {ORD[q]} quarter", f"in the {ORD_WORD[q]} quarter"])


def _loose(rng, s, template):
    return s["quarter"] in (2, 4) and "{CLK} {QTR}" in template and rng.random() < LOOSE_SHARE


def timeouts_text(rng, s):
    """Sentences stating the timeouts in s (empty when the args are omitted)."""
    out = []
    n, o = s.get("timeouts"), s.get("opp_timeouts")
    if n is not None:
        opts = ["no timeouts left", "we have no timeouts", "we're out of timeouts"] if n == 0 else \
            ["1 timeout left", "we have one timeout", "one timeout left"] if n == 1 else \
            [f"{n} timeouts left", f"we have {NUM_WORD[n]} timeouts", f"{NUM_WORD[n]} timeouts left"]
        out.append(_cap(rng.choice(opts)) + ".")
    if o is not None:
        opts = ["they have no timeouts", "they're out of timeouts"] if o == 0 else \
            ["they have one timeout", "they have 1 timeout left"] if o == 1 else \
            [f"they have {o} timeouts left", f"they have {NUM_WORD[o]} timeouts"]
        out.append(_cap(rng.choice(opts)) + ".")
    return " ".join(out)


def with_timeouts(rng, s):
    """Copy of s, sometimes with timeouts and/or opp_timeouts added (most chats omit them)."""
    s = dict(s)
    if rng.random() < TIMEOUT_SHARE:
        who = rng.choice(["off", "off", "off", "both", "opp"])
        if who != "opp":
            s["timeouts"] = rng.choice([0, 0, 1, 1, 2, 2, 3])
        if who != "off":
            s["opp_timeouts"] = rng.choice([0, 1, 2, 2, 3])
    return s


def _finish(rng, s, text):
    extra = timeouts_text(rng, s)
    if not extra:
        return text
    return f"{extra} {text}" if rng.random() < 0.5 else f"{text} {extra}"


def situational_text(rng, s, goal):
    head = goal_head(rng, s) if goal else plain_head(rng, s)
    avoid = "down" in head
    tpl = rng.choice(SIT_TEMPLATES)
    sc, clk, qtr = score_phrase(rng, s, avoid), clock_phrase(rng, s), quarter_phrase(rng, s, _loose(rng, s, tpl))
    fill = {"HEAD": head, "HEAD_CAP": _cap(head), "SC": sc, "SC_CAP": _cap(sc),
            "CLK": clk, "CLK_CAP": _cap(clk), "QTR": qtr, "QTR_CAP": _cap(qtr),
            "ASK": rng.choice(SIT_ASKS)}
    return _finish(rng, s, tpl.format(**fill))


def winprob_text(rng, s, goal):
    head = goal_head(rng, s) if goal else plain_head(rng, s)
    avoid = "down" in head
    tpl = rng.choice(WP_TEMPLATES)
    fill = {"HEAD": head, "HEAD_CAP": _cap(head), "SC": score_phrase(rng, s, avoid),
            "CLK": clock_phrase(rng, s), "QTR": quarter_phrase(rng, s, _loose(rng, s, tpl))}
    return _finish(rng, s, tpl.format(**fill))


def missing_text(rng, s, missing):
    """User text with the facts in `missing` left out; never a goal-to-go spot."""
    down_known, dist_known = "down" not in missing, "distance" not in missing
    dd = None
    if down_known and dist_known:
        dd = down_phrase(rng, s)
    elif down_known:
        dd = f"{ORD[s['down']]} down"
    elif dist_known:
        dd = f"{s['distance']} to go"
    fp = None if "field" in missing else field_phrase(rng, s)
    avoid = dd is not None and "down" in dd
    sc = None if "score" in missing else score_phrase(rng, s, avoid)
    clk = None if "time" in missing else f"{clock_phrase(rng, s)} {quarter_phrase(rng, s)}"
    pieces = [p for p in (dd, fp, sc, clk) if p]
    text = _cap(", ".join(pieces)) + ". " if pieces else ""
    return text + rng.choice(MISSING_CLOSERS)


def missing_question(missing):
    names = [MISSING_NAMES[m] for m in DDF if m in missing]
    if names == ["yards to go"]:
        return "How many yards to go?"
    if len(names) == 1:
        return f"What's the {names[0]}?"
    return f"What's the {', '.join(names[:-1])} and {names[-1]}?"


def supply_text(rng, s, missing, goal):
    """The user's follow-up that gives back exactly the missing facts."""
    parts = []
    for m in MISSING_NAMES:
        if m not in missing:
            continue
        if m == "down":
            parts.append(f"{ORD[s['down']]} down")
        elif m == "distance":
            parts.append("goal to go" if goal else f"{s['distance']} to go")
        elif m == "field":
            parts.append(field_phrase(rng, s))
        elif m == "score":
            parts.append(score_phrase(rng, s, avoid_down=True))
        elif m == "time":
            parts.append(f"{clock_phrase(rng, s)} {quarter_phrase(rng, s)}")
    return "It's " + ", ".join(parts) + "."


def final_answer(rng, res, yl=None):
    """Grounded answer: every number is copied from the tool result (or the user's yard line)."""
    top, second = res["top_3"][0], res["top_3"][1]
    play = top["play"]
    added = f"{top['win_prob_added_pct']:+.1f}%"
    now = f"{res['win_prob_now_pct']:.1f}%"
    if play == "Punt":
        why = (f"It ranks first on win probability added, ahead of {second['play']} at "
               f"{second['win_prob_added_pct']:+.1f}%.")
    elif play == "Field goal":
        why = f"The kick is made {top['success_pct']:.1f}% of the time."
    else:
        kind = "run" if play.startswith("Run") else "pass"
        succ = f"{top['success_pct']:.1f}%"
        if yl is not None:
            why = f"From the {yl}, a {kind} converts {succ} of the time."
        else:
            why = f"A {kind} gains a first down or scores {succ} of the time."
    return rng.choice(ANS_TEMPLATES).format(play=play, added=added, now=now, why=why)


# ---- tool results and messages --------------------------------------------------

_TOOL_CACHE = {}


def tool_content(name, args):
    """json.dumps of the real call_tool result. Cached per (name, args): call_tool is pure."""
    key = (name, json.dumps(args, sort_keys=True))
    if key not in _TOOL_CACHE:
        _TOOL_CACHE[key] = json.dumps(call_tool(name, args))
    return _TOOL_CACHE[key]


def _ok_result(name, args):
    res = json.loads(tool_content(name, args))
    if "error" in res:
        raise AssertionError(f"{name} {args} should be valid but returned {res}")
    return res


def _user(text):
    return {"role": "user", "content": text}


def _call(name, args):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": dict(args)}}]}


def _tool(name, args):
    return {"role": "tool", "name": name, "content": tool_content(name, args)}


def _say(text):
    return {"role": "assistant", "content": text}


def _chat(*turns):
    return [{"role": "system", "content": SYSTEM_PROMPT}, *turns]


# ---- eval leakage ---------------------------------------------------------------

_EVAL = None


def eval_cases():
    global _EVAL
    if _EVAL is None:
        cases = make_cases.build_cases()
        path = os.path.join(ROOT, "evals", "cases.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                cases += [json.loads(line) for line in f if line.strip()]
        _EVAL = cases
    return _EVAL


def _literal_segments(template):
    return [p.strip() for p in re.split(r"\{\w+\}|<\w+>", template) if len(p.strip()) >= 15]


def leakage_violations(examples):
    """Return a list of problems: eval gold args, eval texts, or eval template wording reused."""
    cases = eval_cases()
    gold = {json.dumps(c["gold"], sort_keys=True) for c in cases if c.get("gold")}
    texts = {c["text"] for c in cases}
    problems = []
    for ex in examples:
        for m in ex["messages"]:
            if m["role"] == "user" and m["content"] in texts:
                problems.append(f"{ex['id']}: user text equals an eval case: {m['content']!r}")
            for c in m.get("tool_calls", []):
                if json.dumps(c["function"]["arguments"], sort_keys=True) in gold:
                    problems.append(f"{ex['id']}: call args equal an eval gold dict")
    # Eval templates are lambdas; render them with <key> placeholders to get their wording.
    class Slots(dict):
        def __missing__(self, key):
            return f"<{key}>"
    eval_wording = []
    for fn in make_cases.TEMPLATES:
        eval_wording.append(re.sub(r"<\w+>", "|", fn(Slots())))
    eval_blob = "\n".join(eval_wording)
    for tpl in SIT_TEMPLATES + WP_TEMPLATES + MISSING_CLOSERS + SIT_ASKS:
        for seg in _literal_segments(tpl):
            if seg in eval_blob:
                problems.append(f"template wording reused from eval templates: {seg!r}")
    return problems


# ---- chat builders ----------------------------------------------------------------

def make_situational(rng, s, goal):
    text = situational_text(rng, s, goal)
    res = _ok_result(REC, s)
    return _chat(_user(text), _call(REC, s), _tool(REC, s),
                 _say(final_answer(rng, res, s["yard_line"] if goal else None)))


def make_winprob(rng, s):
    goal = s["field_side"] == "opp" and s["distance"] == s["yard_line"]
    text = winprob_text(rng, s, goal)
    res = _ok_result(WP, s)
    p = f"{res['win_prob_pct']:.1f}"
    return _chat(_user(text), _call(WP, s), _tool(WP, s),
                 _say(rng.choice(WP_ANS_TEMPLATES).format(p=p)))


def make_missing(rng, s, missing):
    return _chat(_user(missing_text(rng, s, missing)), _say(missing_question(missing)))


def apply_defaults(s, omit):
    """Fill the omitted score/clock/quarter with the defaults the assistant assumes."""
    s = dict(s)
    if "score" in omit:
        s["score_diff"] = 0
    if "clock" in omit:
        s["clock"] = "10:00" if "quarter" in omit else "7:30"
    if "quarter" in omit:
        s["quarter"] = 2 if "clock" in omit else 4
    return s


def assume_text(rng, s, omit, goal):
    """User text with the omitted score/clock/quarter left out. Down, distance and field are always given."""
    head = goal_head(rng, s) if goal else plain_head(rng, s)
    avoid = "down" in head
    parts = [_cap(head)]
    if "score" not in omit:
        parts.append(score_phrase(rng, s, avoid))
    clk = None if "clock" in omit else clock_phrase(rng, s)
    qtr = None if "quarter" in omit else quarter_phrase(rng, s)
    time = " ".join(p for p in (clk, qtr) if p)
    if time:
        parts.append(time)
    return _finish(rng, s, ", ".join(parts) + ". " + rng.choice(SIT_ASKS))


def assume_prefix(s, omit):
    """'Assuming a tied game, 10:00 left in the 2nd quarter: ' names each assumed value in plain words."""
    parts = []
    if "score" in omit:
        parts.append("a tied game")
    q = s["quarter"]
    qword = "overtime" if q == 5 else f"the {ORD[q]} quarter"
    if "clock" in omit:
        parts.append(f"{s['clock']} left in {qword}")
    elif "quarter" in omit:
        parts.append(qword)
    return "Assuming " + ", ".join(parts) + ": "


def make_assume(rng, s, omit, goal):
    text = assume_text(rng, s, omit, goal)
    prefix = assume_prefix(s, omit)
    if rng.random() < 0.15:
        res = _ok_result(WP, s)
        answer = rng.choice(WP_ANS_TEMPLATES).format(p=f"{res['win_prob_pct']:.1f}")
        return _chat(_user(text), _call(WP, s), _tool(WP, s), _say(prefix + answer))
    res = _ok_result(REC, s)
    return _chat(_user(text), _call(REC, s), _tool(REC, s),
                 _say(prefix + final_answer(rng, res, s["yard_line"] if goal else None)))


def make_clarify(rng, s, missing, goal):
    res = _ok_result(REC, s)
    return _chat(
        _user(missing_text(rng, s, missing)),
        _say(missing_question(missing)),
        _user(supply_text(rng, s, missing, goal)),
        _call(REC, s), _tool(REC, s),
        _say(final_answer(rng, res, s["yard_line"] if goal else None)),
    )


def make_error_recovery(rng, s, subtype, goal):
    """First call has one realistic mistake that call_tool rejects; the second call is the fix."""
    bad = dict(s)
    if subtype == "own_yard_line":
        bad["yard_line"] = 100 - s["yard_line"]  # yardline_100 typed where yard_line belongs
    elif subtype == "clock_swap":
        sec = int(s["clock"].split(":")[1])
        bad["clock"] = f"{sec}:00"  # "0:26" typed as "26:00"
    else:
        bad["distance"] = 10  # default first-down distance on a goal-to-go
    err = json.loads(tool_content(REC, bad))
    if "error" not in err:
        raise AssertionError(f"{subtype} mistake was not rejected: {bad}")
    res = _ok_result(REC, s)
    text = situational_text(rng, s, goal)
    return _chat(_user(text), _call(REC, bad), _tool(REC, bad),
                 _call(REC, s), _tool(REC, s),
                 _say(final_answer(rng, res, s["yard_line"] if goal else None)))


def make_multi(rng, s1, g1, s2, g2):
    chat = []
    for s, goal in ((s1, g1), (s2, g2)):
        res = _ok_result(REC, s)
        chat += [_user(situational_text(rng, s, goal)), _call(REC, s), _tool(REC, s),
                 _say(final_answer(rng, res, s["yard_line"] if goal else None))]
    return _chat(*chat)


# ---- build --------------------------------------------------------------------------

def kind_counts(n):
    """Exact counts per kind (largest remainder), summing to n."""
    raw = [(k, n * w) for k, w in KIND_WEIGHTS]
    counts = {k: int(x) for k, x in raw}
    left = n - sum(counts.values())
    by_fraction = sorted(range(len(raw)), key=lambda i: -(raw[i][1] - int(raw[i][1])))
    for i in by_fraction[:left]:
        counts[raw[i][0]] += 1
    return counts


def _gold_keys():
    return {json.dumps(c["gold"], sort_keys=True) for c in eval_cases() if c.get("gold")}


def _draw(make):
    """Redraw until the args are not an eval gold dict."""
    gold = _gold_keys()
    while True:
        s = make()
        if json.dumps(s, sort_keys=True) not in gold:
            return s


def _goal_assume(rng, combos, omit):
    """Goal-to-go assume situation. With score, clock and quarter all defaulted, the (down, yard line)
    pair alone fixes the args, so redraw the pair (not just the rng) to dodge an eval gold dict."""
    gold = _gold_keys()
    while True:
        down, yl = combos[rng.randrange(len(combos))]
        s = apply_defaults(goal_situation(rng, down, yl), omit)
        if json.dumps(s, sort_keys=True) not in gold:
            return s


def build(n=2000, seed=SEED):
    """Return (train, val) lists of example dicts. Pure function of (n, seed)."""
    rng = random.Random(seed)
    counts = kind_counts(n)
    n_sit = counts["situational"]
    n_goal = round(GOAL_SHARE * n_sit)
    goal_flags = [True] * n_goal + [False] * (n_sit - n_goal)
    rng.shuffle(goal_flags)
    combos = list(itertools.product(range(1, 5), range(1, 11)))  # (down, yard line)
    rng.shuffle(combos)
    subtypes = list(ERROR_SUBTYPES)
    rng.shuffle(subtypes)

    items, goal_i, sit_i, err_i = [], 0, 0, 0
    for kind in KINDS:
        for _ in range(counts[kind]):
            extra = {}
            if kind == "situational":
                goal = goal_flags[sit_i]
                sit_i += 1
                if goal:
                    down, yl = combos[goal_i % len(combos)]
                    goal_i += 1
                    s = _draw(lambda: goal_situation(rng, down, yl))
                else:
                    s = _draw(lambda: random_situation(rng))
                msgs = make_situational(rng, with_timeouts(rng, s), goal)
            elif kind == "winprob":
                goal = rng.random() < 0.2
                if goal:
                    down, yl = combos[rng.randrange(len(combos))]
                    s = _draw(lambda: goal_situation(rng, down, yl))
                else:
                    s = _draw(lambda: random_situation(rng))
                msgs = make_winprob(rng, with_timeouts(rng, s))
            elif kind == "assume":
                omit = rng.choice(ASSUME_OMIT_CHOICES)
                goal = rng.random() < 0.3
                if goal:
                    s = _goal_assume(rng, combos, omit)
                else:
                    s = _draw(lambda: apply_defaults(random_situation(rng), omit))
                msgs = make_assume(rng, with_timeouts(rng, s), omit, goal)
                extra = {"omitted": list(omit)}
            elif kind == "missing":
                s = _draw(lambda: random_situation(rng))
                missing = _pick_missing(rng)
                msgs = make_missing(rng, s, missing)
                extra = {"omitted": list(missing)}
            elif kind == "clarify":
                missing = _pick_missing(rng, allow_time=False)
                # goal-to-go only when the missing fact is the distance, so user turn 1 has no "goal"
                goal = missing == ("distance",) and rng.random() < 0.4
                if goal:
                    down, yl = combos[rng.randrange(len(combos))]
                    s = _draw(lambda: goal_situation(rng, down, yl))
                else:
                    s = _draw(lambda: random_situation(rng))
                msgs = make_clarify(rng, s, missing, goal)
                extra = {"omitted": list(missing)}
            elif kind == "error_recovery":
                subtype = subtypes[err_i % len(subtypes)]
                err_i += 1
                msgs = _error_chat(rng, subtype, combos)
                extra = {}
            else:  # multi_question
                pair = []
                for _k in range(2):
                    goal = rng.random() < 0.3
                    if goal:
                        down, yl = combos[rng.randrange(len(combos))]
                        pair.append((_draw(lambda: goal_situation(rng, down, yl)), True))
                    else:
                        pair.append((_draw(lambda: random_situation(rng)), False))
                if pair[0][0] == pair[1][0]:
                    pair[1] = (_draw(lambda: random_situation(rng)), False)
                msgs = make_multi(rng, pair[0][0], pair[0][1], pair[1][0], pair[1][1])
                extra = {}
            items.append({"id": f"{kind}-{len(items):05d}", "kind": kind,
                          "messages": msgs, "tools": TOOLS, **extra})

    order = list(range(len(items)))
    rng.shuffle(order)
    n_val = round(VAL_FRACTION * len(items))
    shuffled = [items[i] for i in order]
    return shuffled[n_val:], shuffled[:n_val]


def _pick_missing(rng, allow_time=True):
    """Facts left out of a missing or clarify chat: at least one of down, distance, field."""
    chosen = {m for m in DDF if rng.random() < 0.4} or {rng.choice(DDF)}
    if allow_time:
        chosen |= {m for m in ("score", "time") if rng.random() < 0.3}
    return tuple(m for m in MISSING_NAMES if m in chosen)


def _error_chat(rng, subtype, combos):
    if subtype == "own_yard_line":
        s = _draw(lambda: random_situation(rng))
        s["field_side"] = "own"
        s["yard_line"] = rng.randint(1, 49)
        return make_error_recovery(rng, s, subtype, goal=False)
    if subtype == "clock_swap":
        s = _draw(lambda: random_situation(rng))
        s["clock"] = f"0:{rng.randint(16, 59):02d}"
        return make_error_recovery(rng, s, subtype, goal=False)
    down = rng.randint(1, 4)
    yl = rng.randint(1, 9)  # distance 10 is only a mistake when the goal is closer than 10
    s = _draw(lambda: goal_situation(rng, down, yl))
    return make_error_recovery(rng, s, subtype, goal=True)


def dump_lines(examples):
    return "".join(json.dumps(ex, ensure_ascii=False) + "\n" for ex in examples).encode("utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=2000, help="total chats (train + val)")
    args = ap.parse_args(argv)

    train, val = build(args.n)
    everything = train + val
    problems = leakage_violations(everything)
    if problems:
        print(f"LEAKAGE CHECK FAILED ({len(problems)} problems)", file=sys.stderr)
        for p in problems[:10]:
            print("  " + p, file=sys.stderr)
        return 1

    sit = [ex for ex in everything if ex["kind"] == "situational"]
    goal_sit = [ex for ex in sit if "goal" in ex["messages"][1]["content"].lower()]
    goal_share = len(goal_sit) / len(sit)
    print(f"total chats: {len(everything)}  train: {len(train)}  val: {len(val)}")
    for kind in KINDS:
        c = sum(1 for ex in everything if ex["kind"] == kind)
        print(f"  {kind:<16} {c:5d}  ({100 * c / len(everything):.1f}%)")
    print(f"goal-to-go share of situational: {len(goal_sit)}/{len(sit)} = {100 * goal_share:.1f}%")
    if goal_share < 0.25:
        print("goal-to-go share below 25%", file=sys.stderr)
        return 1

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with open(os.path.join(OUT_DIR, name), "wb") as f:
            f.write(dump_lines(rows))
        print(f"wrote {os.path.join(OUT_DIR, name)} ({len(rows)} chats)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
