# football-lm

Ranks the play calls an NFL offense could make in a given situation by expected
win-probability added, using nflverse play-by-play data (2015-2024).

Standard library plus pandas, pyarrow, scikit-learn and numpy.

## Usage

    py fb.py download                      # fetch data\pbp_{season}.parquet (2015-2024) if missing
    py fb.py train                         # train on 2015-2023, save models\models.pkl, print 2024 evals
    py fb.py ask --down 4 --togo 3 --yardline 3 --clock 0:45 --qtr 4 --diff -4

`--yardline` is yards from the opponent's end zone (yardline_100). `--diff` is offense
score minus defense score. `--timeouts` / `--opp-timeouts` (alias `--def-timeouts`) are timeouts left, 0-3, default 3.

Tests (the model tests are skipped with a message if `models\models.pkl` is missing):

    py -m unittest test_fb -v

## Method (v2)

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

## Results

Held-out season 2024 (models trained on 2015-2023). The versions report different
metrics, so the rows compare the same question only loosely.

| | v1 (per-action WPA regressors) | v2 (outcome + WP models) | v2.1 (4th-down flag, no deep passes inside the 5) |
|---|---|---|---|
| Scenario tests a-e passing | 3 / 5 | 4 / 5 (test b fails) | 4 / 5 (test b fails); new tests i and j pass |
| Run/pass error | WPA MAE 0.017-0.049; model vs mean baseline differs by under 0.001 | outcome log loss 2.848 vs action-baseline 2.937 | outcome log loss 2.856 vs action-baseline 2.937 (slightly worse than v2) |
| Win probability | not modelled | Brier 0.160 (nflverse `wp` 0.158; constant 0.5 gives 0.250) | Brier 0.160 (unchanged) |
| Field goals | WPA MAE 0.037 vs baseline 0.044 | Brier 0.111 vs make-rate baseline 0.123 | Brier 0.111 vs 0.123 (unchanged) |
| Punts | WPA MAE 0.017 vs baseline 0.023 | landing table by punting spot (no separate score) | unchanged |

Test b (4th and 10 from own 20 should punt) still fails in v2.1. The model gives a deep
middle pass a 42.3% chance of a first down on 4th and 10 (46.1% on 3rd and 10), against an
empirical 35.0% for 4th-down deep middle passes of 8-12 yards (n=60, 2015-2023). The
empirical rate for all 4th-down passes of 8-12 yards is 33.9% (n=561). The 1st-3rd down
deep middle rate in the same bucket is 49.3% (n=4183). The model's 4th-down flag moves
the estimate only about 4 points, so it does not close the gap. This is a known limit,
not a tuned result.

## Known limits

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
  first and ten at their 30 (yardline_100 70). Kick returns are not modelled.
- **Approximate turnovers.** A turnover spot is the line of scrimmage mirrored to the
  other team; return yards are ignored.
- **Untargeted dropbacks** (sacks, scrambles, throwaways) are assigned a pass bucket at
  random, weighted by the observed mix. Deep calls really take more sacks.

## LLM layer

Step 1 puts a local language model in front of the ranker. No fine-tuning yet. The model only
chooses arguments and writes the answer; `fb.py` does all the football.

    model (Ollama, local)  ->  harness.py (agent loop)  ->  tools.py (schemas, validation)  ->  fb.py (recommend, wp)

- `prompts.py` holds the system prompt. It tells the model to call a tool for any situational
  question, to ask instead of guessing when down, distance, field position, score or time is
  missing, and to ground the final answer in the tool output.
- Ask or assume: when down, distance or field position is missing (or the facts are
  impossible or contradictory), the assistant asks one short question and makes no tool call.
  When the score or the time left is missing but down, distance and field are given, it assumes
  neutral defaults, calls the tool
  and starts its answer with "Assuming ...", naming each assumed value. Defaults: score missing
  means tied (0); quarter given with no clock means 7:30; clock given with no quarter means
  quarter 4; neither means quarter 2 and 10:00. Timeouts are never assumed.
- `tools.py` defines `recommend_play` and `win_probability` as JSON-schema tools (Ollama's
  OpenAI-style format). `call_tool()` validates every argument (types, ranges, the `own`/`opp`
  enum, `M:SS` clock, distance no longer than the yards to the goal line) and returns
  `{"error": ...}` instead of raising. Optional `timeouts` / `opp_timeouts` (0-3, default 3)
  are echoed in `situation` only when not 3. "Left in the half" means quarter 2 and "left in the
  game" means quarter 4 (rules in `prompts.py`; the SFT generator mixes in that phrasing and
  some timeouts mentions). Field position converts to yardline_100 as
  `own X -> 100 - X`, `opp X -> X`, and the 50 stays 50.
- `harness.py` runs the loop over Ollama `/api/chat` with urllib (no framework). It runs up to
  `max_steps` model calls and returns the answer, the messages and a trace (tool calls with args
  and results, steps, latency). qwen3 models get `think: false`. Temperature is 0.

Needs Ollama running at `http://localhost:11434` with the model pulled, e.g. `qwen2.5:7b`
or `qwen3:8b`. Models load on first use, so the first call is slow.

    py harness.py ask --model qwen2.5:7b "4th and goal from their 3, down 4, 45 seconds left in the 4th. What's the call?"
    py harness.py chat --model qwen2.5:7b          # REPL, empty line to quit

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

### Results: fine-tune vs base models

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

What the fine-tune changed (v1):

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

## Web UI

`ui/` is a small chat app (vanilla HTML/CSS/JS, stdlib server, no build step). `ui/server.py`
serves the page and passes each chat to `harness.run` against Ollama, so it needs the
same setup as the harness. Conversations are kept in the browser's localStorage. The right panel
shows the latest `recommend_play` ranking; the play diagram is a fixed pass-short-right drawing
for now.

    py ui/server.py                      # http://127.0.0.1:8765, model football-qwen3b-q8
    py ui/server.py --host 0.0.0.0       # also reachable from a phone on the same Wi-Fi

`--host 0.0.0.0` has no login: anyone on the network can chat with the model.
