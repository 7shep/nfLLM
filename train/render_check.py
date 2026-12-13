"""Render every SFT chat with the Qwen2.5 chat template (tools included) and report token lengths.

    .venv\\Scripts\\python train/render_check.py

Exits non-zero if any chat fails to render or if one is longer than 3072 tokens.
Loads the tokenizer from models/qwen2.5-3b-instruct only (no network).
"""
import json
import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "qwen2.5-3b-instruct")
DATA_DIR = os.path.join(ROOT, "data", "sft")
MAX_TOKENS = 3072


def load_rows():
    rows = []
    for name in ("train.jsonl", "val.jsonl"):
        with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def token_count(tok, messages, tools):
    out = tok.apply_chat_template(messages, tools=tools, tokenize=True)
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return len(out)


def percentile(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    rows = load_rows()
    lengths, errors = [], []
    for row in rows:
        try:
            lengths.append(token_count(tok, row["messages"], row["tools"]))
        except Exception as e:  # report every failure, then fail below
            errors.append(f"{row['id']}: {type(e).__name__}: {e}")
    print(f"rendered {len(lengths)} of {len(rows)} chats from {DATA_DIR}")
    if errors:
        print(f"{len(errors)} chats failed to render:")
        for e in errors[:10]:
            print("  " + e)
    if lengths:
        s = sorted(lengths)
        print(f"tokens: p50={percentile(s, 0.50)} p95={percentile(s, 0.95)} max={s[-1]} "
              f"min={s[0]} limit={MAX_TOKENS}")
        over = [r["id"] for r, n in zip(rows, lengths) if n > MAX_TOKENS]
        print(f"chats over {MAX_TOKENS} tokens: {len(over)}")
    else:
        over = []

    sample = next((r for r in rows if r["kind"] == "error_recovery"), None)
    if sample is not None:
        print(f"\n--- rendered example: {sample['id']} (kind {sample['kind']}) ---")
        print(tok.apply_chat_template(sample["messages"], tools=sample["tools"], tokenize=False))
        print("--- end ---")

    if errors or over:
        print("FAILED")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
