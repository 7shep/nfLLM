"""football-lm v2: rank an offense's play calls by expected win-probability added.

Predict what happens (outcome models pooled across downs), then value the resulting
state with a win-probability (WP) model. See README.md for the method.
"""
import argparse
import os
import pickle
import sys
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MODEL_PATH = os.path.join(HERE, "models", "models.pkl")
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.parquet"
SEASONS = list(range(2015, 2025))
TEST_SEASON = 2024

LOCS = ["left", "middle", "right"]
PASS_ACTIONS = [f"pass_{length}_{loc}" for length in ("short", "deep") for loc in LOCS]
RUN_ACTIONS = [f"run_{loc}" for loc in LOCS]
RP_ACTIONS = PASS_ACTIONS + RUN_ACTIONS  # the calls the outcome model predicts
ACTIONS = RP_ACTIONS + ["field_goal", "punt"]
ACTION_CODE = {a: i for i, a in enumerate(RP_ACTIONS)}

# Outcome classes: real yardage classes are integers in [GAIN_MIN, GAIN_MAX].
TO, TD = -100, 100
GAIN_MIN, GAIN_MAX = -10, 40

WP_FEATURES = [
    "down", "ydstogo", "yardline_100", "qtr", "half_seconds_remaining",
    "game_seconds_remaining", "score_differential", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
]
FEATURES = WP_FEATURES + ["goal_to_go"]
COLUMNS = FEATURES + [
    "season_type", "play_type", "two_point_attempt", "wpa", "epa",
    "qb_dropback", "pass_length", "pass_location", "run_location",
    "game_id", "posteam", "home_team", "result", "yards_gained", "touchdown",
    "td_team", "interception", "fumble_lost", "safety", "field_goal_result",
    "kick_distance", "return_yards", "touchback", "wp",
]
DROP_PLAY_TYPES = ["no_play", "qb_kneel", "qb_spike", "kickoff", "extra_point"]

# shortcut: kickoff after any score or safety is a touchback to the opponent's 35 (2025 NFL rule, 65 yards to go), upgrade when kick returns are modelled
KICKOFF_SPOT = 65
# shortcut: clock runoff fixed at 6 s (scores, turnovers, kicks) or 30 s (run/pass), upgrade when a clock-runoff model exists
SHORT_CLOCK, LONG_CLOCK = 6, 30


def data_path(season):
    return os.path.join(DATA_DIR, f"pbp_{season}.parquet")


def download():
    os.makedirs(DATA_DIR, exist_ok=True)
    for season in SEASONS:
        path = data_path(season)
        if os.path.exists(path):
            print(f"{season}: already have {path}")
            continue
        print(f"{season}: downloading...")
        tmp = path + ".part"
        urllib.request.urlretrieve(URL.format(season), tmp)
        os.replace(tmp, path)


def load(seasons):
    frames = []
    for season in seasons:
        path = data_path(season)
        if not os.path.exists(path):
            sys.exit(f"missing {path}; run `py fb.py download` first")
        frames.append(pd.read_parquet(path, columns=COLUMNS).assign(season=season))
    return pd.concat(frames, ignore_index=True)


def label_actions(df, rng):
    """Map each play to the play call it represents; unmapped plays become None."""
    action = pd.Series(None, index=df.index, dtype=object)
    is_pass = df.qb_dropback == 1
    located = df.pass_length.notna() & df.pass_location.notna()
    action[is_pass & located] = "pass_" + df.pass_length + "_" + df.pass_location
    # shortcut: untargeted dropbacks spread evenly over pass buckets; deep calls really take more sacks — model this if it matters.
    untargeted = is_pass & ~located
    observed = action[is_pass & located].value_counts(normalize=True).reindex(PASS_ACTIONS, fill_value=0)
    action[untargeted] = rng.choice(PASS_ACTIONS, size=int(untargeted.sum()), p=observed.values)
    is_run = ~is_pass & (df.play_type == "run")
    action[is_run] = "run_" + df.run_location.fillna("middle")[is_run]
    action[df.play_type == "field_goal"] = "field_goal"
    action[df.play_type == "punt"] = "punt"
    return action


def build(seasons=SEASONS):
    df = load(seasons)
    df = df[df.down.notna() & df.season_type.isin(["REG", "POST"])]
    df = df[~df.play_type.isin(DROP_PLAY_TYPES) & (df.two_point_attempt != 1)]
    df = df[df.wpa.notna() & df.epa.notna()]
    df = df.assign(action=label_actions(df, np.random.default_rng(0))).dropna(subset=["action"])
    return df


def outcome_flags(df):
    """Return (turnover mask, touchdown mask) for run/pass plays."""
    to = (df.interception == 1) | (df.fumble_lost == 1)
    td = (df.touchdown == 1) & (df.td_team == df.posteam) & ~to
    return to, td


def outcome_label(df):
    to, td = outcome_flags(df)
    gain = df.yards_gained.clip(GAIN_MIN, GAIN_MAX).round().astype(int)
    return pd.Series(np.where(to, TO, np.where(td, TD, gain)), index=df.index)


def punt_spot(df):
    """Opponent's yardline_100 after each punt (touchback = their 20)."""
    landing = 100 - (df.yardline_100 - df.kick_distance + df.return_yards.fillna(0))
    return np.where(df.touchback == 1, 80, np.clip(landing, 1, 99))


def fit(df):
    # WP model: every filtered scrimmage/kick play, labelled with whether the offense won.
    wp_df = df[df.result.notna() & (df.result != 0) & df.posteam.notna() & df.home_team.notna()]
    home = wp_df.posteam == wp_df.home_team
    won = (home & (wp_df.result > 0)) | (~home & (wp_df.result < 0))
    wp_model = HistGradientBoostingClassifier(random_state=0).fit(wp_df[WP_FEATURES], won.astype(int))

    # Outcome model: run/pass calls pooled across all downs.
    rp = df[df.action.isin(RP_ACTIONS) & df.yards_gained.notna()]
    to, td = outcome_flags(rp)
    big = rp.yards_gained[(rp.yards_gained > GAIN_MAX) & ~to & ~td]
    rep40 = int(round(big.mean()))  # representative yards for the "40+" class
    X = outcome_features(rp)
    outcome_model = HistGradientBoostingClassifier(
        max_iter=100, random_state=0, categorical_features=[True, False, False, False, False],
    ).fit(X, outcome_label(rp))

    # Field goals: P(make) by kick distance (yardline_100 + 17).
    fg = df[(df.action == "field_goal") & df.field_goal_result.isin(["made", "missed"])]
    fg_model = LogisticRegression().fit(fg_features(fg), (fg.field_goal_result == "made").astype(int))

    # Punts: median opponent spot per 5-yard bucket of the punting team's yardline_100.
    punts = df[df.action == "punt"]
    buckets = (punts.yardline_100 // 5 * 5).astype(int)
    medians = pd.Series(punt_spot(punts), index=punts.index).groupby(buckets).median()
    punt_table = {int(k): float(v) for k, v in medians.items()}

    return {
        "wp": wp_model,
        "outcome": outcome_model,
        "outcome_classes": [int(c) for c in outcome_model.classes_],
        "rep40": rep40,
        "fg": fg_model,
        "punt_table": punt_table,
    }


def outcome_features(df):
    return pd.DataFrame({
        "action": df.action.map(ACTION_CODE).astype(int),
        "yardline_100": df.yardline_100.astype(float),
        "ydstogo": df.ydstogo.astype(float),
        "two_min": (df.half_seconds_remaining <= 120).astype(float),
        "fourth": (df.down == 4).astype(float),
    })


def fg_features(df):
    return pd.DataFrame({"distance": df.yardline_100 + 17})


def evaluate(models, test):
    print(f"Held-out {TEST_SEASON} evaluation (models trained on {min(SEASONS)}-{TEST_SEASON - 1})")
    baselines = models["baselines"]

    # WP: same plays, our model vs nflverse's wp column vs constant 0.5.
    wp_test = test[test.result.notna() & (test.result != 0) & test.posteam.notna() & test.home_team.notna() & test.wp.notna()]
    home = wp_test.posteam == wp_test.home_team
    y = ((home & (wp_test.result > 0)) | (~home & (wp_test.result < 0))).astype(int).values
    ours = models["wp"].predict_proba(wp_test[WP_FEATURES])[:, 1]
    bench = wp_test.wp.values
    rows = [
        ("v2 WP model", ours),
        ("nflverse wp column", bench),
        ("constant 0.5", np.full(len(y), 0.5)),
    ]
    print(f"\nWin probability (n={len(y)} plays)")
    print(f"{'model':<22}{'Brier':>8}{'log loss':>10}")
    for name, p in rows:
        print(f"{name:<22}{brier_score_loss(y, p):>8.4f}{log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)):>10.4f}")

    # Outcome: model vs each action's training class frequencies (Laplace-smoothed).
    rp = test[test.action.isin(RP_ACTIONS) & test.yards_gained.notna()]
    classes = models["outcome_classes"]
    y_out = outcome_label(rp).values
    keep = np.isin(y_out, classes)
    rp, y_out = rp[keep], y_out[keep]
    proba = models["outcome"].predict_proba(outcome_features(rp))
    base = np.array([baselines["outcome"][a] for a in rp.action])
    print(f"\nOutcome model (n={len(y_out)} run/pass plays, {len(classes)} classes)")
    print(f"{'model':<22}{'log loss':>10}")
    print(f"{'v2 outcome model':<22}{log_loss(y_out, proba, labels=classes):>10.4f}")
    print(f"{'action baseline':<22}{log_loss(y_out, base, labels=classes):>10.4f}")

    # Field goals: model vs training make rate.
    fg = test[(test.action == "field_goal") & test.field_goal_result.isin(["made", "missed"])]
    made = (fg.field_goal_result == "made").astype(int).values
    p = models["fg"].predict_proba(fg_features(fg))[:, 1]
    print(f"\nField goal (n={len(made)} attempts)")
    print(f"{'model':<22}{'Brier':>8}")
    print(f"{'v2 P(make) model':<22}{brier_score_loss(made, p):>8.4f}")
    print(f"{'training make rate':<22}{brier_score_loss(made, np.full(len(made), baselines['fg_rate'])):>8.4f}")

    print("\nPunt landing (opponent yardline_100 by punting spot):")
    print("  " + ", ".join(f"{k}:{v:.0f}" for k, v in sorted(models["punt_table"].items())))


def train():
    df = build()
    train_df = df[df.season < TEST_SEASON]
    test_df = df[df.season == TEST_SEASON]
    print(f"training plays {len(train_df)}, held-out {TEST_SEASON} plays {len(test_df)}")
    models = fit(train_df)
    # Baselines come from training seasons only.
    rp = train_df[train_df.action.isin(RP_ACTIONS) & train_df.yards_gained.notna()]
    counts = pd.crosstab(rp.action, outcome_label(rp)).reindex(index=RP_ACTIONS, columns=models["outcome_classes"], fill_value=0)
    freq = (counts + 1).div((counts + 1).sum(axis=1), axis=0)  # +1 smoothing keeps every class non-zero
    fg_all = train_df[(train_df.action == "field_goal") & train_df.field_goal_result.isin(["made", "missed"])]
    models["baselines"] = {
        "outcome": {a: freq.loc[a].values for a in RP_ACTIONS},
        "fg_rate": float((fg_all.field_goal_result == "made").mean()),
    }
    evaluate(models, test_df)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(models, f)
    print(f"saved {MODEL_PATH}")


_cache = {}


def load_models():
    if "m" not in _cache:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"{MODEL_PATH} missing; run `py fb.py train` first")
        with open(MODEL_PATH, "rb") as f:
            _cache["m"] = pickle.load(f)
    return _cache["m"]


def legal(action, state):
    yl = state["yardline_100"]
    if action in ("punt", "field_goal") and state["down"] != 4:
        return False
    if action == "field_goal" and yl > 45:
        return False
    if action == "punt" and yl <= 35:
        return False
    # nflverse "deep" means >= 15 air yards; the back of the end zone is yardline_100 + 10 away, so none fit inside the 5.
    if action.startswith("pass_deep") and yl < 5:
        return False
    return True


# ---- win probability -------------------------------------------------------

def flip(state):
    """The same moment from the other team's view: diff negated, timeouts swapped."""
    return {
        **state,
        "score_differential": -state["score_differential"],
        "posteam_timeouts_remaining": state["defteam_timeouts_remaining"],
        "defteam_timeouts_remaining": state["posteam_timeouts_remaining"],
    }


def win_probs(states):
    """P(posteam wins) for each state dict (posteam = team with the ball)."""
    out = np.zeros(len(states))
    live = []
    for i, s in enumerate(states):
        if s["game_seconds_remaining"] <= 0:
            d = s["score_differential"]
            out[i] = 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
        else:
            live.append(i)
    if live:
        X = pd.DataFrame([[states[i][f] for f in WP_FEATURES] for i in live], columns=WP_FEATURES)
        out[live] = load_models()["wp"].predict_proba(X)[:, 1]
    return out


def wp(state):
    return float(win_probs([state])[0])


def values(states):
    """Win probability for the team that just acted, in each resulting state."""
    opp = np.array([bool(s.get("opp_ball", False)) for s in states])
    p = win_probs([flip(s) if o else s for s, o in zip(states, opp)])
    return np.where(opp, 1 - p, p)


# ---- next states -----------------------------------------------------------

def clock_after(state, elapsed):
    """Recompute qtr and half/game seconds after `elapsed` seconds (floored at 0)."""
    game = max(0, state["game_seconds_remaining"] - elapsed)
    if state["qtr"] > 4:  # overtime: the clock is the only time value
        return {"qtr": state["qtr"], "half_seconds_remaining": game, "game_seconds_remaining": game}
    qtr = 4 - (game - 1) // 900 if game > 0 else 4
    secs = game - 900 * (4 - qtr)
    half = 900 * (2 - qtr) + secs if qtr <= 2 else 900 * (4 - qtr) + secs
    return {"qtr": qtr, "half_seconds_remaining": half, "game_seconds_remaining": game}


def _state(state, diff, opp_ball, down, togo, yl, elapsed):
    """Next state, described from the acting team's view; opp_ball says who has the ball."""
    return {
        **state, **clock_after(state, elapsed),
        "score_differential": diff, "opp_ball": opp_ball, "down": down,
        "ydstogo": togo, "yardline_100": yl, "goal_to_go": int(togo == yl),
    }


def _kick_to_opp(state, yl_opp, diff, elapsed=SHORT_CLOCK):
    """Opponent has the ball 1st & 10 at their yardline_100 `yl_opp`."""
    return _state(state, diff, True, 1, min(10, yl_opp), yl_opp, elapsed)


def next_after_td(state):
    return _kick_to_opp(state, KICKOFF_SPOT, state["score_differential"] + 7)  # PAT assumed


def next_after_fg(state, make):
    yl = state["yardline_100"]
    if make:
        return _kick_to_opp(state, KICKOFF_SPOT, state["score_differential"] + 3)
    # Miss: opponent takes over at the kick spot (7 yards behind the line) or their 20, whichever is further back.
    return _kick_to_opp(state, 100 - max(yl + 7, 20), state["score_differential"])


def next_after_punt(state, table):
    return _kick_to_opp(state, punt_landing(state["yardline_100"], table), state["score_differential"])


def punt_landing(yl, table):
    key = int(yl) // 5 * 5
    if key not in table:
        key = min(table, key=lambda k: abs(k - key))
    return int(round(table[key]))


def next_after_turnover(state):
    # shortcut: turnover spot is the line of scrimmage mirrored to the opponent, no return yards, upgrade with return modelling
    return _kick_to_opp(state, 100 - state["yardline_100"], state["score_differential"])


def next_after_gain(state, y):
    """Run/pass that gains `y` yards (not a turnover or a TD class)."""
    yl, togo, down, diff = state["yardline_100"], state["ydstogo"], state["down"], state["score_differential"]
    elapsed = SHORT_CLOCK if state["half_seconds_remaining"] <= 120 else LONG_CLOCK
    new_yl = yl - y
    if new_yl <= 0:
        return next_after_td(state)
    if new_yl >= 100:  # safety: the scoring team takes the free kick
        return _kick_to_opp(state, KICKOFF_SPOT, diff - 2)
    if y >= togo:
        return _state(state, diff, False, 1, min(10, new_yl), new_yl, elapsed)
    if down < 4:
        return _state(state, diff, False, down + 1, togo - y, new_yl, elapsed)
    return _kick_to_opp(state, 100 - new_yl, diff, elapsed)  # turnover on downs


def next_after_outcome(state, cls, rep40):
    if cls == TO:
        return next_after_turnover(state)
    if cls == TD:
        return next_after_td(state)
    return next_after_gain(state, rep40 if cls == GAIN_MAX else cls)


def gains_first_down_or_td(state, cls, rep40):
    """True when a run/pass outcome class is a first down or touchdown."""
    if cls == TO:
        return False
    if cls == TD:
        return True
    y = rep40 if cls == GAIN_MAX else cls
    return state["yardline_100"] - y <= 0 or y >= state["ydstogo"]


# ---- recommendation --------------------------------------------------------

def recommend(state):
    """Legal actions as dicts {action, wp_added, p_success}, best first.

    wp_added = E[win prob after the play] - win prob now. p_success is the first-down-
    or-TD chance for run/pass, the make chance for field goals, and None for punts.
    """
    m = load_models()
    base = wp(state)
    legal_actions = [a for a in ACTIONS if legal(a, state)]
    # (action, p_success, [(prob, next_state), ...])
    plans = []
    rp = [a for a in legal_actions if a in ACTION_CODE]
    if rp:
        X = outcome_features(pd.DataFrame({
            "action": rp, "yardline_100": state["yardline_100"], "ydstogo": state["ydstogo"],
            "half_seconds_remaining": state["half_seconds_remaining"], "down": state["down"],
        }))
        probs = m["outcome"].predict_proba(X)
        classes = m["outcome_classes"]
        for row, a in enumerate(rp):
            outs = [(float(p), next_after_outcome(state, c, m["rep40"])) for c, p in zip(classes, probs[row]) if p > 0]
            success = sum(p for c, p in zip(classes, probs[row]) if gains_first_down_or_td(state, c, m["rep40"]))
            plans.append((a, float(success), outs))
    if "field_goal" in legal_actions:
        p = float(m["fg"].predict_proba(fg_features(pd.DataFrame({"yardline_100": [state["yardline_100"]]})))[0, 1])
        plans.append(("field_goal", p, [(p, next_after_fg(state, True)), (1 - p, next_after_fg(state, False))]))
    if "punt" in legal_actions:
        plans.append(("punt", None, [(1.0, next_after_punt(state, m["punt_table"]))]))

    flat = [s for _, _, outs in plans for _, s in outs]
    vals = iter(values(flat)) if flat else iter([])
    out = []
    for action, success, outs in plans:
        ev = sum(p * next(vals) for p, _ in outs)
        out.append({"action": action, "wp_added": float(ev - base), "p_success": success})
    return sorted(out, key=lambda r: -r["wp_added"])


def clock_to_secs(clock):
    minutes, seconds = clock.split(":")
    return int(minutes) * 60 + int(seconds)


def make_state(down, togo, yardline, clock, qtr, diff, timeouts=3, opp_timeouts=3):
    """Build the feature dict recommend() expects from the human-readable situation."""
    secs = clock_to_secs(clock)
    if qtr <= 4:
        game = 900 * (4 - qtr) + secs
        half = 900 * (2 - qtr) + secs if qtr <= 2 else 900 * (4 - qtr) + secs
    else:  # overtime
        game = half = secs
    return {
        "down": down, "ydstogo": togo, "yardline_100": yardline, "qtr": qtr,
        "half_seconds_remaining": half, "game_seconds_remaining": game,
        "score_differential": diff, "posteam_timeouts_remaining": timeouts,
        "defteam_timeouts_remaining": opp_timeouts,
        "goal_to_go": int(togo == yardline),
    }


def pretty(action):
    return action.replace("_", " ").capitalize()


def pct(x):
    return f"{x * 100:+.1f}%"


def explain(state, clock, recs):
    yl, down, togo = state["yardline_100"], state["down"], state["ydstogo"]
    if yl > 50:
        spot = f"own {100 - yl}"
    else:
        spot = "the 50" if yl == 50 else f"the {yl}"
    ordinal = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}[down]
    dd = f"{ordinal} & goal at {spot}" if state["goal_to_go"] else f"{ordinal} & {togo} at {spot}"
    qtr = "OT" if state["qtr"] > 4 else f"Q{state['qtr']}"
    diff = state["score_differential"]
    score = "tied" if diff == 0 else (f"up {diff}" if diff > 0 else f"down {-diff}")
    best = recs[0]
    extra = ""
    if best["p_success"] is not None:
        verb = "makes" if best["action"] == "field_goal" else "converts"
        extra = f", {verb} {best['p_success'] * 100:.0f}%"
    text = f"{dd}, {clock} left in {qtr}, {score} -> {pretty(best['action'])} (win prob {pct(best['wp_added'])}{extra})."
    nxt = [f"{pretty(r['action']).lower()} ({pct(r['wp_added'])})" for r in recs[1:3]]
    if nxt:
        text += " Next best: " + ", ".join(nxt) + "."
    return text


def ask(args):
    state = make_state(args.down, args.togo, args.yardline, args.clock, args.qtr, args.diff,
                       args.timeouts, args.opp_timeouts)
    recs = recommend(state)
    print(explain(state, args.clock, recs))
    print()
    print(f"{'Rank':>4}  {'Action':<20} {'Win prob added':>14} {'Success %':>10}")
    for i, r in enumerate(recs, 1):
        succ = "-" if r["p_success"] is None else f"{r['p_success'] * 100:.1f}%"
        print(f"{i:>4}  {pretty(r['action']):<20} {pct(r['wp_added']):>14} {succ:>10}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="fb.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch nflverse play-by-play parquet files for 2015-2024")
    sub.add_parser("train", help="train WP, outcome, FG models on 2015-2023 and evaluate on 2024")
    a = sub.add_parser("ask", help="rank legal play calls for a game situation")
    a.add_argument("--down", type=int, required=True)
    a.add_argument("--togo", type=int, required=True)
    a.add_argument("--yardline", type=int, required=True, help="yards from opponent end zone (yardline_100)")
    a.add_argument("--clock", required=True, help="time left in quarter, m:ss")
    a.add_argument("--qtr", type=int, required=True)
    a.add_argument("--diff", type=int, required=True, help="offense score minus defense score")
    a.add_argument("--timeouts", type=int, default=3, choices=range(4), help="offense timeouts left, 0-3")
    a.add_argument("--opp-timeouts", "--def-timeouts", dest="opp_timeouts", type=int, default=3,
                   choices=range(4), help="defense timeouts left, 0-3")
    args = parser.parse_args()
    if args.cmd == "download":
        download()
    elif args.cmd == "train":
        train()
    else:
        ask(args)


if __name__ == "__main__":
    main()
