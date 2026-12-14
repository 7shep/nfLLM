# Working on nfLLM (football-lm)

nfLLM is a local NFL play-calling assistant. A fine-tuned Qwen2.5-3B-Instruct turns a
plain-English game situation into a tool call; the tools run a win-probability ranker
trained on nflverse play-by-play data. The model picks the arguments and writes the answer.
`fb.py` does all the football.

## Layout

- `fb.py`: ranker. Downloads nflverse data, trains the outcome and win-probability models
  (`models/models.pkl`), and ranks plays by expected WPA.
- `tools.py`: the `recommend_play` / `win_probability` JSON-schema tools. `call_tool()` validates,
  fills defaults and returns `{"error": ...}` with fix hints; it never raises.
- `prompts.py`: the system prompt (call a tool, ask or assume, ground the answer).
- `harness.py`: stdlib agent loop over Ollama `/api/chat` (`ask` and `chat` commands).
- `evals/`: case generators, `real_cases.jsonl`, `run_eval.py`, results in `evals/results/`.
- `train/`: SFT data generator, QLoRA training, LoRA merge, Ollama `Modelfile`.
- `ui/`: stdlib web chat (`ui/server.py`, vanilla HTML/CSS/JS, no build step).

## Commands (Windows: `py`, or `.venv\Scripts\python` for torch/training)

    py -m unittest test_fb test_harness -v
    .venv\Scripts\python -m unittest train.test_make_sft train.test_train_qlora -v
    py evals/run_eval.py --model football-qwen3b-q8 [--cases evals/real_cases.jsonl]
    py ui/server.py

Tests that need `models/models.pkl` skip with a message when it is missing. Evals and the UI
need Ollama running at `http://localhost:11434`.

## Rules

- Keep the runtime (fb.py, tools, harness, evals, ui) on the standard library plus
  `requirements.txt`. Training dependencies go in `requirements-train.txt` only.
- Never commit `data/`, `models/`, `.venv/`, tokens or local paths. Weights are published as
  release assets or on Hugging Face, never in git.
- Commit as `7shep <68706402+7shep@users.noreply.github.com>`, never a personal email.
- Work in visible steps: one change, one eval or test run, one commit that reports the numbers.
  Any change to tools, prompts or training data gets an eval run before its result is claimed.
- One run at temperature 0 per model and set: treat differences of a few points as noise.
- Licenses: code is MIT (`LICENSE`); weights are a Qwen2.5-3B-Instruct derivative under the Qwen
  Research License, non-commercial (`LICENSE-QWEN`, `NOTICE`). Keep "Built with Qwen" in the
  README and model card.
- The GPU is 8 GB. Do not load Ollama models while a training run is using it.
