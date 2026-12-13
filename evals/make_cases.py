"""Write evals/cases.jsonl: 50 templated plus 6 hand-written (half/game/timeouts) situational cases with gold args, 10 missing-info cases, and 6 assume cases (score or time left out; gold is the assumed default).

    py evals/make_cases.py          # deterministic: same seed, same file every time
"""
import json
import os
import random

SEED = 20261212
N_SITUATIONAL = 50
ORDINAL = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
QTR_WORD = {1: "first", 2: "second", 3: "third", 4: "fourth"}

# Each template takes the parts of one situation and returns a question. Gold args are
# always the situation itself, so every template must state all of them.
TEMPLATES = [
    lambda p: f"{p['dd']} {p['fld']}, {p['sc']}, {p['clk']} left in the {p['qo']} quarter. What's the call?",
    lambda p: f"we're {p['fld']}, {p['dd'].lower()}, {p['sc']}, {p['clk']} left in the {p['qo']}. what should we run?",
    lambda p: f"{p['dd']} {p['fld']}. {p['sc'].capitalize()}. {p['clk']} to go in the {p['qw']} quarter. What do we do?",
    lambda p: f"{p['fld']}, {p['dd'].lower()}, {p['sc']}, {p['qn']}, {p['clk_short']} on the clock. Best play?",
    lambda p: f"{p['qn']}: {p['dd'].lower()}, we're {p['fld']}, {p['sc']}, {p['clk']} left. Should we go for it?",
    lambda p: f"we're {p['fld']}, {p['dd'].lower()} ({p['sc']}), {p['clk']} left in the {p['qo']}. call?",
    lambda p: f"Situation: {p['down_word']} down, {p['dtg']}, ball {p['fld']}, {p['sc']}, {p['clk_short']} left in Q{p['q']}. Recommend a play.",
    lambda p: f"{p['dd']} {p['fld']}, {p['qw']} quarter with {p['clk']} left, {p['sc']}. Punt, kick, or go? What gives us the best win chance?",
    lambda p: f"{p['fld']} - {p['dd'].lower()}. {p['sc'].capitalize()}. {p['clk']} left, {p['qo']} quarter. What's the play?",
    lambda p: f"{p['dd']}, {p['fld']}, {p['sc']}, {p['clk_long']} left in the {p['qw']}. Which call maximizes our odds?",
]

# Missing-info prompts. Gold behaviour: no tool call, one clarifying question.
MISSING = [
    "what play should I run?",
    "it's 3rd down, what do I do?",
    "4th down, what's the call?",
    "we're on their 30, what should we call?",
    "what should we call on 2nd and long in the 4th?",
    "we're down 7 with 2 minutes left. what do we run?",
    "should we go for it on fourth down?",
    "give me the best play right now",
    "1st and 10, what's the play?",
    "we're tied, 3rd and 7. what's the call?",
]

# Hand-written cases for "the half" / "the game" wording and timeouts. Gold carries
# timeouts / opp_timeouts only when the text states them.
def _g(down, distance, side, yl, quarter, clock, diff, **tos):
    return {"down": down, "distance": distance, "field_side": side, "yard_line": yl,
            "quarter": quarter, "clock": clock, "score_diff": diff, **tos}


EXTRA = [
    ("half", "4th and 3 from midfield, down 3, 40 seconds left in the half. What's the call?",
     _g(4, 3, "own", 50, 2, "0:40", -3)),
    ("half", "3rd and 8 on our own 25, up 4, 1:10 before halftime. What do we run?",
     _g(3, 8, "own", 25, 2, "1:10", 4)),
    ("game", "2nd and 6 at their 38, trailing by 6, 55 seconds left in the game. Best play?",
     _g(2, 6, "opp", 38, 4, "0:55", -6)),
    ("timeouts", "1st and 10 on our 30, tied, 2:00 left in the game and we have 2 timeouts left. What do we run?",
     _g(1, 10, "own", 30, 4, "2:00", 0, timeouts=2)),
    ("timeouts", "4th and 2 on their 40, down 2, 0:25 left in the 4th. We have no timeouts and they have one timeout. Call?",
     _g(4, 2, "opp", 40, 4, "0:25", -2, timeouts=0, opp_timeouts=1)),
    ("timeouts", "3rd and goal from their 6, down 5, 1:30 left in the half, one timeout left. What's the play?",
     _g(3, 6, "opp", 6, 2, "1:30", -5, timeouts=1)),
]


# Assume cases: score and/or time left out. Gold carries the defaults the assistant fills in:
# score 0, clock 7:30 (quarter given), quarter 4 (clock given), quarter 2 and clock 10:00 (neither).
ASSUME = [
    ("assume-score", "3rd and 6 at the opponent's 33, 3:10 left in the 3rd quarter. What do we run?",
     _g(3, 6, "opp", 33, 3, "3:10", 0)),
    ("assume-clock", "1st and 10 at our own 25, tied, 3rd quarter. What's the play?",
     _g(1, 10, "own", 25, 3, "7:30", 0)),
    ("assume-quarter", "4th and 2 at their 40, down 4, 1:30 left. Best play?",
     _g(4, 2, "opp", 40, 4, "1:30", -4)),
    ("assume-neither", "2nd and 8 at our own 30, up 6. Your call?",
     _g(2, 8, "own", 30, 2, "10:00", 6)),
    ("assume-both", "1st and goal from their 4. What do we run?",
     _g(1, 4, "opp", 4, 2, "10:00", 0)),
    ("assume-4th", "4th and 4 at their 38. Go for it or kick?",
     _g(4, 4, "opp", 38, 2, "10:00", 0)),
]


def _situation(rng):
    down = rng.choice([1, 2, 3, 4])
    if down == 1:
        distance = 10
    else:
        distance = {2: rng.randint(1, 12), 3: rng.randint(1, 15), 4: rng.randint(1, 10)}[down]
    if rng.random() < 0.2:  # goal-to-go territory: opponent side, close to the goal line
        field_side, yard_line = "opp", rng.randint(1, 10)
    elif rng.random() < 0.04:
        field_side, yard_line = "own", 50
    else:
        field_side = rng.choice(["own", "opp"])
        yard_line = rng.randint(1, 49)
    yardline_100 = 50 if yard_line == 50 else (100 - yard_line if field_side == "own" else yard_line)
    if distance > yardline_100:  # cannot need more yards than the goal line: goal to go
        distance = yardline_100
    quarter = rng.choice([1, 2, 3, 4])
    total = rng.randint(1, 899)
    clock = f"{total // 60}:{total % 60:02d}"
    score_diff = rng.randint(-21, 21)
    return {"down": down, "distance": distance, "field_side": field_side,
            "yard_line": yard_line, "quarter": quarter, "clock": clock, "score_diff": score_diff}


def _parts(rng, s):
    d, dist, q = s["down"], s["distance"], s["quarter"]
    goal = dist == s["yard_line"] and s["field_side"] == "opp"
    if s["yard_line"] == 50:
        fld = rng.choice(["at midfield", "on the 50"])
    elif s["field_side"] == "own":
        fld = rng.choice([f"on our own {s['yard_line']}", f"from our own {s['yard_line']}", f"on our {s['yard_line']}"])
    else:
        fld = rng.choice([f"on their {s['yard_line']}", f"at the opponent's {s['yard_line']}", f"from their {s['yard_line']}"])
    if goal:
        dd = f"{ORDINAL[d]} and goal"
        dtg = "goal to go"
    else:
        sep = rng.choice(["and", "&"])
        dd = f"{ORDINAL[d]} {sep} {dist}"
        dtg = f"{dist} to go"
    if not goal and dist >= 8 and rng.random() < 0.3:
        dd = f"{dd} (long)"
    diff = s["score_diff"]
    if diff == 0:
        sc = rng.choice(["tied", "the game is tied"])
    elif diff > 0:
        sc = rng.choice([f"up {diff}", f"leading by {diff}"])
    else:
        sc = rng.choice([f"down {-diff}", f"trailing by {-diff}"])
    m, sec = s["clock"].split(":")
    m, sec = int(m), int(sec)
    clk = f"{m}:{sec:02d}"
    if m == 0:
        clk_long = f"{sec} seconds"
    elif sec == 0:
        clk_long = f"{m} minutes"
    else:
        clk_long = f"{m} minutes and {sec} seconds"
    clk_short = s["clock"]
    return {
        "dd": dd, "dtg": dtg, "fld": fld, "sc": sc, "clk": clk, "clk_long": clk_long,
        "clk_short": clk_short, "qo": f"{ORDINAL[q]}", "qw": QTR_WORD[q], "qn": f"Q{q}",
        "q": q, "down_word": ORDINAL[d],
    }


def build_cases():
    """Return the list of case dicts. Pure function of SEED, so it is deterministic."""
    rng = random.Random(SEED)
    cases = []
    for i in range(N_SITUATIONAL):
        s = _situation(rng)
        template_id = i % len(TEMPLATES)
        text = TEMPLATES[template_id](_parts(rng, s))
        cases.append({"id": f"sit-{i + 1:02d}", "kind": "situational", "template": template_id,
                      "text": text, "gold": s})
    for j, (tag, text, gold) in enumerate(EXTRA, N_SITUATIONAL + 1):
        cases.append({"id": f"sit-{j:02d}", "kind": "situational", "template": tag,
                      "text": text, "gold": gold})
    for i, text in enumerate(MISSING, 1):
        cases.append({"id": f"miss-{i:02d}", "kind": "missing", "template": None,
                      "text": text, "gold": None})
    for i, (tag, text, gold) in enumerate(ASSUME, 1):
        cases.append({"id": f"assume-{i:02d}", "kind": "assume", "template": tag,
                      "text": text, "gold": gold})
    return cases


def write_cases(path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for c in build_cases():
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.jsonl")
    write_cases(out)
    print(f"wrote {len(build_cases())} cases to {out}")
