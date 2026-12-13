# football-lm

Ranks the play calls an NFL offense could make in a given situation by expected
win-probability added, using nflverse play-by-play data (2015-2024).

Standard library plus pandas, pyarrow, scikit-learn and numpy.

## Usage

    py fb.py download                      # fetch data\pbp_{season}.parquet (2015-2024) if missing
    py fb.py train                         # train on 2015-2023, save models\models.pkl, print 2024 evals
    py fb.py ask --down 4 --togo 3 --yardline 3 --clock 0:45 --qtr 4 --diff -4

`--yardline` is yards from the opponent's end zone (yardline_100). `--diff` is offense
score minus defense score. `--timeouts` / `--opp-timeouts` default to 3.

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
