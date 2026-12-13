"""football-lm: rank an offense's play calls by predicted win-probability added (WPA)."""
import argparse
import os
import pickle
import sys
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MODEL_PATH = os.path.join(HERE, "models", "models.pkl")
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.parquet"
SEASONS = list(range(2015, 2025))
TEST_SEASON = 2024

LOCS = ["left", "middle", "right"]
PASS_ACTIONS = [f"pass_{length}_{loc}" for length in ("short", "deep") for loc in LOCS]
RUN_ACTIONS = [f"run_{loc}" for loc in LOCS]
ACTIONS = PASS_ACTIONS + RUN_ACTIONS + ["field_goal", "punt"]

FEATURES = [
    "down", "ydstogo", "yardline_100", "qtr", "half_seconds_remaining",
    "game_seconds_remaining", "score_differential", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "goal_to_go",
]
COLUMNS = FEATURES + [
    "season_type", "play_type", "two_point_attempt", "wpa", "epa",
    "qb_dropback", "pass_length", "pass_location", "run_location",
]
DROP_PLAY_TYPES = ["no_play", "qb_kneel", "qb_spike", "kickoff", "extra_point"]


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


def fit(df):
    models = {"wpa": {}, "epa": {}, "baseline": {}}
    for action in ACTIONS:
        sub = df[df.action == action]
        for target in ("wpa", "epa"):
            models[target][action] = HistGradientBoostingRegressor(random_state=0).fit(sub[FEATURES], sub[target])
        models["baseline"][action] = sub.wpa.mean()
    return models


def evaluate(models, train, test):
    rows = []
    for action in ACTIONS:
        sub = test[test.action == action]
        if sub.empty:
            continue
        mae_model = np.abs(models["wpa"][action].predict(sub[FEATURES]) - sub.wpa).mean()
        mae_base = np.abs(models["baseline"][action] - sub.wpa).mean()
        n_train = int((train.action == action).sum())
        rows.append((action, n_train, len(sub), mae_model, mae_base))
    table = pd.DataFrame(rows, columns=["action", "n_train", "n_test", "model_mae", "baseline_mae"])
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def train():
    df = build()
    train_df = df[df.season < TEST_SEASON]
    test_df = df[df.season == TEST_SEASON]
    models = fit(train_df)
    print(f"Held-out {TEST_SEASON} WPA MAE (trained on {min(SEASONS)}-{TEST_SEASON - 1}; baseline = action's mean training WPA)")
    evaluate(models, train_df, test_df)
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
    return True


def recommend(state):
    """Return [(action, predicted_wpa, predicted_epa)] for legal actions, best WPA first."""
    m = load_models()
    X = pd.DataFrame([{f: state[f] for f in FEATURES}])
    out = []
    for action in ACTIONS:
        if legal(action, state):
            out.append((action, float(m["wpa"][action].predict(X)[0]), float(m["epa"][action].predict(X)[0])))
    return sorted(out, key=lambda r: -r[1])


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
    best, wpa, epa = recs[0]
    text = f"{dd}, {clock} left in {qtr}, {score} -> {pretty(best)} (win prob {pct(wpa)}, EPA {epa:+.1f})."
    nxt = [f"{pretty(a).lower()} ({pct(w)})" for a, w, _ in recs[1:3]]
    if nxt:
        text += " Next best: " + ", ".join(nxt) + "."
    return text


def ask(args):
    state = make_state(args.down, args.togo, args.yardline, args.clock, args.qtr, args.diff,
                       args.timeouts, args.opp_timeouts)
    recs = recommend(state)
    print(explain(state, args.clock, recs))
    print()
    print(f"{'Rank':>4}  {'Action':<20} {'Win prob added':>14} {'EPA':>7}")
    for i, (action, wpa, epa) in enumerate(recs, 1):
        print(f"{i:>4}  {pretty(action):<20} {pct(wpa):>14} {epa:>+7.2f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="fb.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch nflverse play-by-play parquet files for 2015-2024")
    sub.add_parser("train", help="train per-action WPA/EPA models and evaluate on 2024")
    a = sub.add_parser("ask", help="rank legal play calls for a game situation")
    a.add_argument("--down", type=int, required=True)
    a.add_argument("--togo", type=int, required=True)
    a.add_argument("--yardline", type=int, required=True, help="yards from opponent end zone (yardline_100)")
    a.add_argument("--clock", required=True, help="time left in quarter, m:ss")
    a.add_argument("--qtr", type=int, required=True)
    a.add_argument("--diff", type=int, required=True, help="offense score minus defense score")
    a.add_argument("--timeouts", type=int, default=3)
    a.add_argument("--opp-timeouts", type=int, default=3)
    args = parser.parse_args()
    if args.cmd == "download":
        download()
    elif args.cmd == "train":
        train()
    else:
        ask(args)


if __name__ == "__main__":
    main()
