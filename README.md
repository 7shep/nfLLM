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
   position, distance and a two-minute flag. Classes: turnover, touchdown, or yards
   gained clipped to [-10, 40].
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
only from yardline_100 > 35.

## Results

Held-out season 2024 (models trained on 2015-2023). The two versions report different
metrics, so the rows compare the same question only loosely.

| | v1 (per-action WPA regressors) | v2 (outcome + WP models) |
|---|---|---|
| Scenario tests a-e passing | 3 / 5 | 4 / 5 (test b fails) |
| Run/pass error | WPA MAE 0.017-0.049; model vs mean baseline differs by under 0.001 | outcome log loss 2.848 vs action-baseline 2.937 |
| Win probability | not modelled | Brier 0.160 (nflverse `wp` 0.158; constant 0.5 gives 0.250) |
| Field goals | WPA MAE 0.037 vs baseline 0.044 | Brier 0.111 vs make-rate baseline 0.123 |
| Punts | WPA MAE 0.017 vs baseline 0.023 | landing table by punting spot (no separate score) |

Test b (4th and 10 from own 20 should punt) fails under v2: the model rates a deep pass
at about 47% to convert, close to the empirical 49% for deep middle passes of 8-12 yards
from the 75-85 yard line on 1st-3rd down. The pooled model has no 4th-down-specific
defensive behaviour, so that conversion rate is not discounted for 4th down. This is a
known limit, not a tuned result.

## Known limits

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
