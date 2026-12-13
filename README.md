# football-lm

Ranks the play calls an NFL offense could make in a given situation by predicted
win-probability added (WPA), using nflverse play-by-play data (2015-2024).

Standard library plus pandas, pyarrow, scikit-learn and numpy.

## Usage

    py fb.py download                      # fetch data\pbp_{season}.parquet (2015-2024) if missing
    py fb.py train                         # train on 2015-2023, save models\models.pkl, print 2024 MAE
    py fb.py ask --down 4 --togo 3 --yardline 3 --clock 0:45 --qtr 4 --diff -4

`--yardline` is yards from the opponent's end zone (yardline_100). `--diff` is offense
score minus defense score. `--timeouts` / `--opp-timeouts` default to 3.

Tests (skipped with a message if `models\models.pkl` is missing):

    py -m unittest test_fb -v

## How it works

- Each play is labelled with the play call: pass_{short|deep}_{left|middle|right},
  run_{left|middle|right}, field_goal, or punt. Dropbacks with no target location
  (sacks, scrambles, throwaways) are assigned a pass bucket at random.
- One HistGradientBoostingRegressor per action predicts WPA, and one predicts EPA.
  Features are pre-snap only: down, distance, field position, quarter, clock,
  score differential, timeouts and goal-to-go.
- `recommend()` returns legal actions sorted by predicted WPA. Punt and field goal
  are only on 4th down; field goal only from yardline_100 <= 45; punt only from
  yardline_100 > 35.

## Caveats

- Models are fit on observed play calls, so they reflect what teams chose to do in
  each situation, not what would be best. Rare situations have few training plays.
- The random assignment of untargeted dropbacks ignores that deep calls take more sacks.
