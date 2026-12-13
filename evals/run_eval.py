"""Run evals/cases.jsonl through the harness and score it.

    py evals/run_eval.py --model qwen2.5:7b            # all 72 cases in evals/cases.jsonl
    py evals/run_eval.py --model qwen3:8b --limit 30   # quick run, sampled in proportion to each kind
    py evals/run_eval.py --model qwen3:8b --cases evals/real_cases.jsonl

Writes evals/results/<model>.json (per-case results and the summary) and prints a summary table.
"""
import argparse
import datetime
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import fb  # noqa: E402
import harness  # noqa: E402
from tools import apply_defaults, to_yardline_100  # noqa: E402

CASES = os.path.join(HERE, "cases.jsonl")
SIT_KINDS = ("situational", "assume")  # scored on the tool call; "assume" also checks the "Assuming" line
NO_GO = ("Punt", "Field goal")  # tool play names that are not a go for it
RESULTS_DIR = os.path.join(HERE, "results")
ARG_KEYS = ["down", "distance", "field_side", "yard_line", "quarter", "clock", "score_diff"]

# Extra phrasings that count as naming a play, on top of fb.pretty(action).lower().
SYNONYMS = {
    "pass_short_left": ["short pass to the left", "short left pass"],
    "pass_short_middle": ["short pass up the middle", "short middle pass", "short pass middle"],
    "pass_short_right": ["short pass to the right", "short right pass"],
    "pass_deep_left": ["deep pass to the left", "deep left pass"],
    "pass_deep_middle": ["deep pass up the middle", "deep middle pass"],
    "pass_deep_right": ["deep pass to the right", "deep right pass"],
    "run_left": ["run to the left", "left run"],
    "run_middle": ["run up the middle", "middle run"],
    "run_right": ["run to the right", "right run"],
    "field_goal": ["field goal attempt", "kick a field goal", "kick the field goal", "kick the fg"],
    "punt": ["punt the ball"],
}


def sanitize(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def _names(action):
    return [fb.pretty(action).lower()] + SYNONYMS.get(action, [])


def is_grounded(answer, top):
    """True if the answer names the top action and names it before any other action."""
    text = answer.lower()

    def first_pos(action):
        hits = [text.find(n) for n in _names(action)]
        hits = [h for h in hits if h >= 0]
        return min(hits) if hits else None

    top_pos = first_pos(top)
    if top_pos is None:
        return False
    others = [p for a in fb.ACTIONS if a != top for p in [first_pos(a)] if p is not None]
    return all(top_pos < p for p in others)


def gold_top_action(gold):
    state = fb.make_state(gold["down"], gold["distance"], to_yardline_100(gold["field_side"], gold["yard_line"]),
                          gold["clock"], gold["quarter"], gold["score_diff"],
                          gold.get("timeouts", 3), gold.get("opp_timeouts", 3))
    return fb.recommend(state)[0]["action"]


def arg_matches(args, gold):
    """Per-arg correctness. Field position is judged on yardline_100, so midfield passes either side."""
    out = {}
    for k in ARG_KEYS:
        if k not in args:
            out[k] = False
            continue
        v = args[k]
        if k == "clock":
            try:
                out[k] = fb.clock_to_secs(v) == fb.clock_to_secs(gold[k])
            except (ValueError, AttributeError, TypeError):
                out[k] = False
        elif k == "field_side":
            yl = args.get("yard_line")
            valid = v in ("own", "opp") and isinstance(yl, int) and not isinstance(yl, bool) and 1 <= yl <= 50
            out[k] = bool(valid and to_yardline_100(v, yl) == to_yardline_100(gold[k], gold["yard_line"]))
        else:
            out[k] = v == gold[k]
    for k in ("timeouts", "opp_timeouts"):  # scored only when the case states them
        if k in gold:
            out[k] = args.get(k) == gold[k]
    return out


def top_play(out):
    """The top play of the first successful recommend_play result the model got, or None."""
    for c in out["tool_calls"]:
        if c["name"] == "recommend_play" and "top_3" in (c["result"] or {}):
            return c["result"]["top_3"][0]["play"]
    return None


def score_situational(out, case):
    gold = case["gold"]
    first = next((c for c in out["tool_calls"] if c["name"] == "recommend_play"), None)
    args = first["args"] if first else {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    # Judge the situation the tool actually ran: an omitted quarter/clock/score gets the tool's default.
    matches = arg_matches(apply_defaults(args)[0], gold) if first else {k: False for k in ARG_KEYS}
    top = gold_top_action(gold)
    return {
        "tool_called": first is not None,
        "first_args": args if first else None,
        "arg_matches": matches,
        "exact": bool(first) and all(matches.values()),
        "gold_top": top,
        "grounded": is_grounded(out["answer"], top),
    }


def pct(n, d):
    return round(100.0 * n / d, 1) if d else 0.0


def summarize(rows, situational, missing, assume, go):
    all_calls = [c for r in rows for c in r["tool_calls"]]
    errors = sum(1 for c in all_calls if "error" in (c["result"] or {}))
    n_sit, n_miss, n_ass, n_go = len(situational), len(missing), len(assume), len(go)
    arg_acc = {k: pct(sum(r["arg_matches"][k] for r in situational), n_sit) for k in ARG_KEYS} if n_sit else {}
    lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    return {
        "n_situational": n_sit,
        "n_missing": n_miss,
        "n_assume": n_ass,
        "assume_stated_rate": pct(sum("Assuming" in r["answer"] for r in assume), n_ass),
        "n_go": n_go,
        "go_rate": pct(sum(r["top_play"] not in NO_GO for r in go), n_go),
        "tool_call_rate": pct(sum(r["tool_called"] for r in situational), n_sit),
        "arg_accuracy": arg_acc,
        "arg_accuracy_mean": round(sum(arg_acc.values()) / len(arg_acc), 1) if arg_acc else 0.0,
        "exact_match_rate": pct(sum(r["exact"] for r in situational), n_sit),
        "abstain_rate": pct(sum(r["abstained"] for r in missing), n_miss),
        "asked_question_rate": pct(sum(r["asked_question"] for r in missing), n_miss),
        "grounded_rate": pct(sum(r["grounded"] for r in situational), n_sit),
        "invalid_call_rate": pct(errors, len(all_calls)),
        "tool_calls_total": len(all_calls),
        "tool_errors_total": errors,
        "case_failures": sum(1 for r in rows if r.get("error")),
        "mean_latency_s": round(sum(lat) / len(lat), 2) if lat else 0.0,
    }


def print_table(model, s):
    print(f"\nSummary for {model} ({s['n_situational']} tool-scored incl. {s['n_assume']} assume, "
          f"{s['n_missing']} missing-info)")
    print(f"{'metric':<26}{'value':>10}")
    print("-" * 36)
    print(f"{'tool_call_rate (%)':<26}{s['tool_call_rate']:>10}")
    for k, v in s["arg_accuracy"].items():
        print(f"{'arg ' + k + ' (%)':<26}{v:>10}")
    print(f"{'arg accuracy mean (%)':<26}{s['arg_accuracy_mean']:>10}")
    print(f"{'exact match, all args (%)':<26}{s['exact_match_rate']:>10}")
    print(f"{'assume_stated (%)':<26}{s['assume_stated_rate']:>10}")
    print(f"{'go_rate, expect go (%)':<26}{s['go_rate']:>10}")
    print(f"{'abstain_rate (%)':<26}{s['abstain_rate']:>10}")
    print(f"{'asked a question (%)':<26}{s['asked_question_rate']:>10}")
    print(f"{'grounded_rate (%)':<26}{s['grounded_rate']:>10}")
    print(f"{'invalid_call_rate (%)':<26}{s['invalid_call_rate']:>10}")
    print(f"{'mean latency (s)':<26}{s['mean_latency_s']:>10}")
    print(f"{'case failures':<26}{s['case_failures']:>10}")


def load_cases(limit, path=CASES):
    """All cases, or a subset of `limit` cases: each kind gets its share (largest remainder), in file order."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit is None or limit >= len(rows):
        return rows
    by_kind = {}
    for i, r in enumerate(rows):
        by_kind.setdefault(r["kind"], []).append(i)
    quota = {k: limit * len(ix) / len(rows) for k, ix in by_kind.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: -(quota[k] - take[k]))[:limit - sum(take.values())]:
        take[k] += 1
    chosen = {i for k, ix in by_kind.items() for i in ix[:take[k]]}
    return [r for i, r in enumerate(rows) if i in chosen]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="run_eval.py")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None, help="run a subset of N cases, proportional to each kind")
    parser.add_argument("--cases", default=CASES, help="cases file (default evals/cases.jsonl)")
    args = parser.parse_args()

    cases = load_cases(args.limit, args.cases)
    print(f"warming up {args.model} ...", flush=True)
    try:
        harness.chat(args.model, [{"role": "user", "content": "hello"}])
    except Exception as e:  # report and carry on; the cases will show the same error
        print(f"warm-up failed: {e}", flush=True)

    rows = []
    for i, case in enumerate(cases, 1):
        row = {"id": case["id"], "kind": case["kind"], "text": case["text"], "gold": case["gold"],
               "expect": case.get("expect")}
        try:
            out = harness.run([{"role": "user", "content": case["text"]}], args.model)
            row.update({"answer": out["answer"], "tool_calls": out["trace"]["tool_calls"],
                        "steps": out["trace"]["steps"], "latency_s": out["trace"]["latency_s"],
                        "max_steps_hit": out["trace"]["max_steps_hit"]})
        except Exception as e:
            row.update({"answer": "", "tool_calls": [], "steps": 0, "latency_s": None,
                        "max_steps_hit": False, "error": f"{type(e).__name__}: {e}"})
        row["top_play"] = top_play(row)
        if case["kind"] in SIT_KINDS:
            row.update(score_situational(row, case))
            row["abstained"] = False
            row["asked_question"] = False
        else:
            row["abstained"] = not row["tool_calls"] and not row.get("error")
            row["asked_question"] = "?" in row["answer"]
            row["tool_called"] = bool(row["tool_calls"])
            row["arg_matches"] = {k: False for k in ARG_KEYS}
            row["exact"] = False
            row["grounded"] = False
        rows.append(row)
        print(f"[{i:>2}/{len(cases)}] {case['id']} steps={row['steps']} "
              f"latency={row['latency_s']}s calls={[c['name'] for c in row['tool_calls']]}"
              + (f" ERROR={row['error']}" if row.get("error") else ""), flush=True)

    situational = [r for r in rows if r["kind"] in SIT_KINDS]
    missing = [r for r in rows if r["kind"] == "missing"]
    assume = [r for r in rows if r["kind"] == "assume"]
    go = [r for r in rows if r.get("expect") == "go"]
    summary = summarize(rows, situational, missing, assume, go)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = "" if os.path.abspath(args.cases) == os.path.abspath(CASES) else "_" + os.path.splitext(os.path.basename(args.cases))[0]
    path = os.path.join(RESULTS_DIR, f"{sanitize(args.model)}{suffix}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "limit": args.limit, "cases_file": os.path.basename(args.cases),
                   "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
                   "summary": summary, "cases": rows}, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print_table(args.model, summary)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
