# nfLLM

**Ask an NFL play-calling question in plain English. Get the call that adds the most win probability.**

[![Release](https://img.shields.io/badge/release-v1.0-blue)](../../releases/tag/v1.0)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Weights: Qwen Research License](https://img.shields.io/badge/weights-Qwen%20Research%20(non--commercial)-orange)](LICENSE-QWEN)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![Runs locally](https://img.shields.io/badge/runs-locally%20on%20Ollama-lightgrey)

**Built with Qwen.** nfLLM is a QLoRA fine-tune of
[Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) wrapped in a small custom
tool-calling harness. The language model never invents football advice. It reads your question,
fills in a tool call, and explains the result. The football comes from a play ranker trained on
ten seasons of real NFL play-by-play data (nflverse, 2015-2024). Everything runs on your own
machine: a 3.3 GB model and an 8 GB laptop GPU are enough.

## Demo

These are real transcripts from the v1.0 model (`football-qwen3b-q8`), answers unedited, from
the eval run in [`evals/results/football-qwen3b-q8_real_cases.json`](evals/results/football-qwen3b-q8_real_cases.json).
Tool calls and results are reformatted for reading.

**A late-game third down, with the score left out**

```text
You:   3rd and 3, 2 timeouts, 1:30 left at our 32

Tool:  recommend_play {"down": 3, "distance": 3, "field_side": "own", "yard_line": 32,
                       "quarter": 4, "clock": "1:30", "score_diff": 0, "timeouts": 2}
       -> win prob now 52.8%
          1. Pass deep middle   +9.0% WP   success 61.6%
          2. Pass deep right    +8.3% WP   success 58.5%
          3. Pass deep left     +7.3% WP   success 55.5%

nfLLM: Assuming a tied game, 1:30 left in the 4th quarter: Pass deep middle ranks first.
       It adds +9.0% to our win chance, which sits at 52.8% right now. A pass gains a first
       down or scores 61.6% of the time.
```

**Go for it on fourth down?**

```text
You:   4th n 1 at their 40, we're down 4, 10:12 left in the 3rd

Tool:  recommend_play {"down": 4, "distance": 1, "field_side": "opp", "yard_line": 40,
                       "quarter": 3, "clock": "10:12", "score_diff": -4}
       -> win prob now 32.2%
          1. Run right          +8.5% WP   success 74.9%
          2. Pass deep right    +7.8% WP   success 58.8%
          3. Pass short middle  +7.4% WP   success 66.0%

nfLLM: Our win chance is 32.2% right now. Run right adds the most, at +8.5%. A run gains a
       first down or scores 74.9% of the time.
```

**Not enough information: it asks instead of guessing**

```text
You:   4th and 1
nfLLM: What's the field position?
```

The same flow is available as a local web chat (`ui/`), which shows the full ranking next to
the conversation.

## How it works

```text
 "4th n 1 at their 40, down 4..."
              |
              v
 +---------------------------+   tool call (JSON)   +---------------------------+
 |  football-qwen3b          | -------------------> |  tools.py                 |
 |  Qwen2.5-3B-Instruct      |                      |  validate, fill defaults, |
 |  + LoRA, served by Ollama | <------------------- |  explain errors           |
 +---------------------------+   result or error    +---------------------------+
              ^                                                  |
              | harness.py runs the loop                         v
              | (max 4 model calls)                 +---------------------------+
              |                                     |  fb.py ranker             |
       answer grounded in                           |  outcome model + WP model |
       the tool output                              |  trained on nflverse PBP  |
                                                    +---------------------------+
```

1. **The ranker (`fb.py`)** predicts what each legal call (nine run/pass directions and depths,
   punt, field goal) is likely to produce, then values every resulting game state with a
   win-probability model. Plays are ranked by expected win-probability added (WPA).
2. **The tools (`tools.py`)** expose the ranker to the model as two JSON-schema functions.
3. **The harness (`harness.py`)** runs the conversation: model, tool, model, answer.
4. **The model** is fine-tuned to fill the tool's arguments exactly and to write short,
   grounded answers.

## The harness

`harness.py` is about 125 lines of standard-library Python. There is no agent framework: it
posts to Ollama's `/api/chat` with `urllib`, runs any tool calls the model makes, feeds the
results back, and stops at a final answer or after `max_steps` (4) model calls. Every run
returns the answer, the full message list and a trace: each tool call with its arguments and
result, the step count, latency, and whether the step limit was hit. The evals and the web UI
are both built on that trace.

Settings are pinned for repeatable runs: temperature 0, `num_ctx` 8192, and `think: false`
for qwen3 models.

### Tools

Both tools take the same game situation:

| Argument | Meaning |
|---|---|
| `down` | 1 to 4 |
| `distance` | yards to go, 1 to 99; in goal-to-go, the yards to the goal line |
| `field_side` | `own` or `opp`, as the announcer says it ("our 20", "their 40") |
| `yard_line` | 1 to 50, as the announcer says it |
| `quarter` | 1 to 4, or 5 for overtime |
| `clock` | time left in the quarter, `M:SS` |
| `score_diff` | offense points minus defense points |
| `timeouts`, `opp_timeouts` | optional, 0 to 3, default 3 |

- **`recommend_play`** ranks the legal calls by win probability added and returns the current
  win probability, the top three plays with their WPA and success rate, and a plain-English summary of the
  situation.
- **`win_probability`** returns only the offense's current chance of winning.

### Why it works

A 3B model is not reliable enough to give football advice from its own weights, and is not
very reliable at filling a tool call either. nfLLM gets around both:

- **The model does no football.** Its only jobs are to turn a sentence into seven numbers and to
  explain the result. Every recommendation comes from a model trained on real plays.
- **Arguments match how people talk.** The model sends "own 20" or "opp 40" and the tool
  converts them to the ranker's coordinates (`own X -> 100 - X`, `opp X -> X`). A small model
  is bad at arithmetic, so it never has to do any.
- **Every call is validated.** `call_tool()` checks types, ranges, the clock format and that
  the distance fits on the field. It never raises: a bad call returns `{"error": ...}`.
- **Errors say how to fix them.** When the fix is certain, the error spells out the corrected
  call, for example the goal-to-go distance, or "40:00" meaning 40 seconds. Otherwise it says
  to change only the bad argument. The model gets another step to retry.
- **Ask or assume.** The system prompt (`prompts.py`) sets a clear rule. If down, distance or
  field position is missing, ask one short question and make no call. If only the score or
  time is missing, assume a neutral value, call the tool, and start with "Assuming ...". The
  tool applies the same defaults (tied; 7:30 if only the quarter is given; Q4 if only the
  clock is given; otherwise Q2 10:00) and reports them back.
- **Grounding.** The prompt requires the answer to name the top play and use the tool's
  numbers. The evals check that it does.
- **Fine-tuning on the exact contract.** The training chats were generated by calling the real
  tools, so the model learned the exact schema, the error messages and the retry pattern it
  sees at run time.

## The model

| | |
|---|---|
| Base model | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |
| Method | QLoRA (4-bit NF4 base), LoRA r=16, alpha 32, dropout 0.05, all attention and MLP projections |
| Trainable parameters | 29.9M (0.96%) |
| Data | 1,900 train + 100 validation synthetic chats from `train/make_sft.py` |
| Schedule | 2 epochs, lr 2e-4 cosine, 3% warmup, gradient accumulation 16, max length 3,072, loss on assistant tokens only |
| Hardware | one RTX 3050 laptop GPU, 8 GB (6.0 GiB peak) |
| Final validation loss | 0.0192 |
| Served as | `football-qwen3b-q8`: merged to bf16, then Q8_0 in Ollama (3.3 GB) |

The training chats cover many phrasings, goal-to-go, "left in the half/game" wording,
timeouts, missing-information questions (where the right answer is a question and no tool
call), assumed score or clock, and tool errors followed by a corrected retry. Every tool
message in the data is the real output of `tools.call_tool()`.

See [MODEL_CARD.md](MODEL_CARD.md) for the full card.

## Results

On the evals, the fine-tuned 3B beats its own base model and qwen3:8b at filling the tool
call exactly:

| | v1.0 (Q8_0) | qwen2.5:3b (base) | qwen2.5:7b | qwen3:8b |
|---|---|---|---|---|
| Exact match, all 7 args (72 generated cases) | **90.3%** | 75.8% | 67.7% | 80.6% |
| Exact match, all 7 args (24 real-phrasing cases) | **85.7%** | 38.1% | 42.9% | 76.2% |
| Asks when info is missing (generated cases) | **100%** | 30% | 40% | 50% |
| Answer grounded in tool output (real cases) | **100%** | 42.9% | 57.1% | 81.0% |

Each model was run once at temperature 0. The v1.0 column was run after a tool improvement
(defaults and fix hints), so part of its lead comes from the tools. Full tables, methods and
caveats are under [Evaluation details](#evaluation-details).

## Quickstart

You need Python 3.9+ and [Ollama](https://ollama.com). Training or merging the model also
needs PyTorch.

### 1. The ranker

```powershell
pip install -r requirements.txt
py fb.py download     # nflverse play-by-play 2015-2024 into data/
py fb.py train        # trains on 2015-2023 and writes models/models.pkl (or use the release asset)
py fb.py ask --down 4 --togo 3 --yardline 3 --clock 0:45 --qtr 4 --diff -4
```

`models.pkl` is attached to the v1.0 release. It needs the exact library versions in
`requirements.txt`.

### 2. The model

The v1.0 release has the LoRA adapter. Merge it into the base model and import it into Ollama:

```powershell
pip install -r requirements-train.txt     # install torch for your CUDA from pytorch.org first
hf download Qwen/Qwen2.5-3B-Instruct --local-dir models/qwen2.5-3b-instruct
# unzip nfllm-v1.0-lora-adapter.zip into models/lora-qwen3b
python train/merge_lora.py                # writes models/merged-qwen3b (bf16, runs on CPU)
copy train\Modelfile models\merged-qwen3b\Modelfile
ollama create football-qwen3b-q8 -q q8_0 -f models/merged-qwen3b/Modelfile
```

Use Q8_0 or f16. The Q4_K_M export loses most of the fine-tune's gain (see the results).

### 3. Ask

```powershell
py harness.py ask --model football-qwen3b-q8 "4th and goal from their 3, down 4, 45 seconds left. What's the call?"
py harness.py chat --model football-qwen3b-q8     # REPL, empty line to quit
py ui/server.py                                   # web chat at http://127.0.0.1:8765
```

The harness works with any Ollama model that supports tools, so you can compare against base
models, for example `--model qwen2.5:7b`.

### Train it yourself

```powershell
python train/make_sft.py          # data/sft/train.jsonl and val.jsonl (deterministic)
python train/train_qlora.py       # LoRA adapter into models/lora-qwen3b
py evals/run_eval.py --model football-qwen3b-q8
py evals/run_eval.py --model football-qwen3b-q8 --cases evals/real_cases.jsonl
```

### Tests

```powershell
py -m unittest test_fb test_harness -v
python -m unittest train.test_make_sft train.test_train_qlora -v
```

## Repository layout

```text
fb.py            ranker: data download, outcome + win-probability models, recommend()
tools.py         tool schemas, validation, defaults, error hints
prompts.py       system prompt
harness.py       agent loop over Ollama (ask / chat)
evals/           eval cases, runner, results
train/           SFT data generator, QLoRA training, LoRA merge, Ollama Modelfile
ui/              local web chat (stdlib server, vanilla JS)
MODEL_CARD.md    model card for the weights
```

## Known limits

- **The ranker overrates some long plays.** The outcome model is overfit in places and can show
  close to 100% success for some calls, which inflates their WPA. A retrain with stronger
  regularization is planned. Treat the numbers as a ranking aid, not ground truth.
- **4th-down selection bias.** Teams go for it when they expect to convert, so the data
  overstates 4th-down conversion. On 4th and 10 from its own 20 the ranker does not pick
  the punt.
- **Follow-up turns lose context.** In a chat, a follow-up question can drop the quarter, clock
  or score from earlier turns.
- **Yard lines over 50.** "Own 57" is rejected by the tool, and the model often fails to recover.
- **Missing information in real phrasing.** On the real-question set the model asks for missing
  details in only 1 of 3 cases.
- **Simplified football.** No penalties, kick returns, two-point tries or real clock runoff.
  See the ranker limits below.

## Roadmap

- Retrain the outcome model with stronger regularization to remove the near-100% success rates.
- Carry the game situation across chat turns.
- Retrain the model on yard lines over 50 and more real phrasing.
- Publish the Q8_0 GGUF on Hugging Face.
- A play diagram in the web UI that matches the recommended call.

## License

- **Code:** MIT. See [LICENSE](LICENSE).
- **Model weights** (the LoRA adapter and any merged or quantized export): a derivative of
  Qwen2.5-3B-Instruct, under the **Qwen RESEARCH LICENSE AGREEMENT**. Non-commercial use only.
  See [LICENSE-QWEN](LICENSE-QWEN) and [NOTICE](NOTICE).
- **Data:** nflverse play-by-play data is downloaded by `fb.py` and not redistributed here.

Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

## Acknowledgements

- [nflverse](https://github.com/nflverse/nflverse-data) for the open play-by-play data.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen2.5-3B-Instruct.
- [Ollama](https://ollama.com), Hugging Face [PEFT](https://github.com/huggingface/peft) and
  [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes).

---

# Technical details

## Ranker method (ranker v2)

Predict what happens, then value the resulting state.

1. **Outcome model.** One HistGradientBoostingClassifier over outcome classes for the
   nine run/pass calls. It is pooled across all downs, so it uses the call, field
   position, distance, a two-minute flag and a 4th-down flag (so 4th-down plays can shift
   the outcome probabilities while other downs stay pooled). Classes: turnover, touchdown,
   or yards gained clipped to [-10, 40].
2. **Kicks and punts.** Field goal make probability is a logistic regression on kick
   distance. Punts land at the median opponent spot for the punting team's 5-yard bucket.
3. **Win-probability model.** HistGradientBoostingClassifier for P(offense wins) from
   down, distance, field position, clock, score and timeouts, trained on every filtered
   play.
4. **Value.** For each legal action, the next state is built from the outcome
   probabilities (first down, turnover, touchdown, turnover on downs, field goal, punt),
   and `wp_added` = expected win probability after the play minus win probability now.

`recommend()` returns dicts `{action, wp_added, p_success}` for legal actions, best first.
Punt and field goal are only on 4th down; field goal only from yardline_100 <= 45; punt
only from yardline_100 > 35. Deep passes are only legal from yardline_100 >= 5 (a deep
pass needs 15+ air yards, and the back of the end zone is 10 yards past the line).

## Ranker results

Held-out season 2024 (models trained on 2015-2023). The versions report different
metrics, so the rows compare the same question only loosely.

| | ranker v1 (per-action WPA regressors) | ranker v2 (outcome + WP models) | ranker v2.1 (4th-down flag, no deep passes inside the 5) |
|---|---|---|---|
| Scenario tests a-e passing | 3 / 5 | 4 / 5 (test b fails) | 4 / 5 (test b fails); new tests i and j pass |
| Run/pass error | WPA MAE 0.017-0.049; model vs mean baseline differs by under 0.001 | outcome log loss 2.848 vs action-baseline 2.937 | outcome log loss 2.856 vs action-baseline 2.937 (slightly worse than v2) |
| Win probability | not modelled | Brier 0.160 (nflverse `wp` 0.158; constant 0.5 gives 0.250) | Brier 0.160 (unchanged) |
| Field goals | WPA MAE 0.037 vs baseline 0.044 | Brier 0.111 vs make-rate baseline 0.123 | Brier 0.111 vs 0.123 (unchanged) |
| Punts | WPA MAE 0.017 vs baseline 0.023 | landing table by punting spot (no separate score) | unchanged |

Test b (4th and 10 from own 20 should punt) still fails in ranker v2.1. The model gives a deep
middle pass a 42.3% chance of a first down on 4th and 10 (46.1% on 3rd and 10), against an
empirical 35.0% for 4th-down deep middle passes of 8-12 yards (n=60, 2015-2023). The
empirical rate for all 4th-down passes of 8-12 yards is 33.9% (n=561). The 1st-3rd down
deep middle rate in the same bucket is 49.3% (n=4183). The model's 4th-down flag moves
the estimate only about 4 points, so it does not close the gap. This is a known limit,
not a tuned result.

## Ranker limits

- **4th-down selection bias.** Teams go for it on 4th down when they expect to convert, so
  4th-down data overstates conversion. The pooled outcome model, including the 4th-down
  flag, can still overstate 4th-down conversion, which is the likely cause of test b.
- **Selection bias.** Play-call outcomes are observed given the call teams chose, and the
  outcome model pools across downs. Defenses play 4th down differently, so pass/run
  outcome rates on other downs can overstate 4th-down conversion.
- **Fixed clock runoff.** Runoff is 6 s for scores, turnovers and kicks, and 6 s or 30 s
  for run/pass depending on the two-minute flag. Real clock runoff is not modelled.
- **No penalties.** Penalties, challenges and two-point attempts are not modelled.
- **Kickoff touchback assumption.** After every score and safety the opponent starts
  first and ten at their 35 (yardline_100 65), the touchback spot since the 2025 rule change.
  Kick returns are not modelled.
- **Approximate turnovers.** A turnover spot is the line of scrimmage mirrored to the
  other team; return yards are ignored.
- **Untargeted dropbacks** (sacks, scrambles, throwaways) are assigned a pass bucket at
  random, weighted by the observed mix. Deep calls really take more sacks.

## Evaluation details

Evals (`evals/`):

- `make_cases.py` writes `evals/cases.jsonl` deterministically (seed fixed): 50 situational
  questions from 10 phrasing templates with gold arguments, 6 hand-written cases for half/game
  wording and timeouts (`sit-51`..`sit-56`; timeouts are scored only where the case states them), 10 missing-info questions whose
  gold behaviour is to ask a question and make no tool call, and 6 `assume` cases (score or
  clock left out) whose gold is a tool call with the defaults and an answer starting "Assuming".
- `run_eval.py --model M [--limit N] [--cases FILE]` runs the cases through the harness and writes
  `evals/results/<model>.json` (per-case results and summary), then prints a table. Metrics:
  tool-call rate, per-argument and all-argument accuracy (field position judged on
  yardline_100, so midfield passes either side), abstain rate on missing-info cases,
  grounded rate (the answer names the gold top play first, using the pretty name or a synonym
  from `SYNONYMS`), invalid-call rate (tool calls that returned an error), assume-stated rate, go rate on cases
  whose gold is "go", and mean latency. `--limit N` runs a subset stratified in proportion to
  the case kinds; `--cases evals/real_cases.jsonl` runs the real-question set.

Unit tests need no model: `py -m unittest test_harness -v`.

### Fine-tune vs base models

`football-qwen3b` is Qwen2.5-3B-Instruct after QLoRA on 1,900 synthetic chats (`train/`), merged
and imported to Ollama twice (`train/merge_lora.py`): `football-qwen3b-f16` (unquantized, 6.2 GB),
`football-qwen3b-q8` (Q8_0, 3.3 GB) and `football-qwen3b` (Q4_K_M, 1.9 GB). All runs at temperature 0 with
`num_ctx` 8192. Results in `evals/results/`.

Main set (`evals/cases.jsonl`, 72 cases: 62 tool-scored incl. 6 assume, 10 missing-info):

| Metric | fine-tune Q8_0 | fine-tune f16 | fine-tune Q4_K_M | qwen2.5:3b | qwen2.5:7b | qwen3:8b |
|---|---|---|---|---|---|---|
| tool_call_rate | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| arg accuracy, mean of 7 args | 98.6% | 98.2% | 95.6% | 96.1% | 94.0% | 97.2% |
| exact match, all 7 args | **90.3%** | **90.3%** | 77.4% | 75.8% | 67.7% | 80.6% |
| abstain_rate, missing-info | 100.0% | **100.0%** | 100.0% | 30.0% | 40.0% | 50.0% |
| assume_stated | 83.3% | 66.7% | 16.7% | 16.7% | 83.3% | 100.0% |
| grounded_rate | 95.2% | 93.5% | 83.9% | 85.5% | 77.4% | 91.9% |
| invalid_call_rate | 9.0% | 11.6% | 39.8% | 11.0% | 19.2% | 11.1% |
| mean latency | 6.6 s | 8.6 s | 6.5 s | 6.5 s | 8.7 s | 8.8 s |

Real-question set (`evals/real_cases.jsonl`, 24 cases: 21 tool-scored incl. 7 assume, 3 missing-info):

| Metric | fine-tune Q8_0 | fine-tune f16 | fine-tune Q4_K_M | qwen2.5:3b | qwen2.5:7b | qwen3:8b |
|---|---|---|---|---|---|---|
| tool_call_rate | 100.0% | 100.0% | 95.2% | 100.0% | 100.0% | 100.0% |
| arg accuracy, mean of 7 args | 98.6% | 95.2% | 83.0% | 85.0% | 84.4% | 96.6% |
| exact match, all 7 args | **85.7%** | 71.4% | 33.3% | 38.1% | 42.9% | 76.2% |
| abstain_rate, missing-info | 33.3% | 33.3% | 33.3% | 0.0% | 0.0% | 33.3% |
| assume_stated | 100.0% | 85.7% | 28.6% | 14.3% | 85.7% | 100.0% |
| go_rate, expect go | 100.0% | 100.0% | 91.7% | 91.7% | 100.0% | 100.0% |
| grounded_rate | 100.0% | 90.5% | 57.1% | 42.9% | 57.1% | 81.0% |
| invalid_call_rate | 18.5% | 18.5% | 64.4% | 63.4% | 40.7% | 8.7% |
| mean latency | 7.2 s | 9.3 s | 7.9 s | 8.0 s | 9.2 s | 8.6 s |

The main set has no go-for-it cases, so go_rate applies only to the real set.

The Q8_0 column is after the tool change below; the other columns were run before it, so the
Q8_0 lead is partly the tool, not the model.

**Tool change: defaults and fix hints.** `recommend_play` now fills in what the user left out
instead of rejecting the call: a tied score, 7:30 left if only the quarter is given (10:00
otherwise), and Q4 if only the clock is given (Q2 otherwise). The result lists these under
`assumed` so the answer can say so. Errors now spell out the corrected call where the fix is
certain (goal-to-go distance, "40:00" meaning 40 seconds) and otherwise say to change only the
bad argument. For Q8_0 this cut invalid calls on the main set from 16.7% to 9.0% (12 to 6 tool
errors) and raised assume_stated from 67% to 83%. The real set stayed at 18.5%.
The scorer now applies the same defaults before comparing first-call arguments, so an omitted
field counts as correct only when the default matches the expected value. Before-and-after
exact match (88.7% to 90.3% main, 81.0% to 85.7% real) is therefore not a pure model comparison.

Still failing: a yard line over 50 ("own 70", "own 57"). Hints there made the model guess the
wrong side or loop, so that error stays plain. The model then drops arguments on retry and
returns an empty answer, and on the real set it now loops on "own 57" where it used to ask
(asked-question rate 66.7% to 33.3%). That needs retraining, not wording.

What the fine-tune changed:

- **Unquantized, it beats every base model on the main set** (exact match 90% vs 81% for
  qwen3:8b) and it asks for missing down, distance or field position every time, against 30%
  for the base 3B. On real phrasing it is close to qwen3:8b (71% vs 76% exact match) at under
  half the size.
- **Q4_K_M quantization undoes most of it.** The 4-bit export drops arguments on retries and
  sometimes sends yardline_100 as `yard_line`; invalid calls go from 12% to 40%. The base 3B
  survives the same quantization (Ollama's `qwen2.5:3b` is Q4_K_M), so a LoRA fine-tune
  needs a gentler export. **Q8_0 keeps nearly all of the f16 result** at half the size and
  the base 3B's latency, so it is the one to serve.
- **Still weak:** abstaining on real missing-info questions (1 of 3) and recovering from a
  rejected yard line over 50.

Earlier 60-case baselines (before assume cases and the `num_ctx` pin) are in git history.

Exact match and grounding score only the first `recommend_play` call. Field position counts as
correct when yardline_100 matches, so midfield passes either side. Single run per model and set at
temperature 0, so treat differences of a few points as noise.

Failure patterns seen in the earlier 60-case base-model runs:

- **Missing-info questions.** qwen2.5 called `recommend_play` on 5 of 10 questions that lacked
  down, distance or field position, and filled in made-up values. qwen3 abstained on 9 of 10.
- **Field position.** qwen2.5 sometimes sent yardline_100 (93 for "their 7") as `yard_line`,
  which the tool rejects. qwen3 did this less often.
- **Goal to go.** qwen3 often sent distance 10 in goal situations ("1st and goal from their 5"),
  which the tool rejects with a message that tells it to use the yard line.
- **Score.** qwen2.5 read "down 18" and "trailing by 9" as a score of 0 in a few cases.
- **Clock.** qwen2.5 wrote "26:00" for "26 seconds" once, and "45:00" for "45 seconds" in the
  harness check.
