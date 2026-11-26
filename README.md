# Premier League 2026-27 Score Predictor

Fits team attack and defense ratings to Premier League results (Dixon-Coles
maximum likelihood) and predicts the rest of the 2026-27 season: match odds and
likeliest scorelines, the next few gameweeks with injury news applied, a
projected final table, and an honest record of how it has done so far.

## Weekly update

```bash
python3 -m venv venv              # first time only
source venv/bin/activate
pip install -r requirements.txt   # first time only
python update.py                  # run after each gameweek
```

If Understat is down, `python update.py --no-understat` (see below).
`--weeks N` changes how many gameweeks the outlook covers (default 6).

| Output | What it is |
|---|---|
| `predictions_2026_2027.csv` | All 380 fixtures. Played ones show what the model predicted *before* that gameweek next to the real score; upcoming ones use today's model |
| `projected_table_2026_2027.csv` | Final table: real results locked in, the rest simulated, with an 80% points range |
| `outlook_2026_2027.csv` | The next gameweeks, with the injury/suspension adjustment |
| `track_record_2026_2027.csv` | Walk-forward accuracy so far |
| `site/` | A browsable page (`index.html`) and the JSON it reads |

## How it works

1. **Data.** Five past seasons (2021-22 to 2025-26) and this season's results
   from football-data.co.uk; per-match expected goals (xG) for past seasons
   from Understat (this season's xG is in the football-data file). The live
   schedule and player news come from the free Fantasy Premier League (FPL)
   API. A snapshot of the schedule is kept as a fallback.
2. **Model.** Dixon-Coles: each team has an attack and a defense rating, plus
   home advantage and a low-score correction (rho). Only attack is constrained
   to sum to zero; defense stays free, so it sets the league's scoring level.
   Recent matches count more (decay 0.002 per day).
3. **Ensemble.** One model is fit on xG and one on actual goals, and their
   score grids are averaged. Rho always uses actual scores.
4. **Promoted clubs** start from the rating of a typical 18th-placed team and
   are pulled toward their own results as they play (Gaussian prior, sd 0.3).
5. **Scorelines.** Each match gets win/draw/loss odds and its three likeliest
   scores with their probabilities. One scoreline can't carry the whole
   prediction: 1-1 is often the single likeliest score even when one team is
   clearly favoured.
6. **Projected table.** 20,000 simulated seasons. Real results are fixed; only
   remaining matches are simulated. Each simulation also nudges every team's
   ratings randomly (sd 0.20), because ratings are estimates and teams change.
7. **Next gameweeks** (experimental). Players flagged by FPL are treated as
   missing match by match: until an "expected back" or suspension date, for one
   gameweek if doubtful, and with fading probability if no return date. A
   team's expected goals drop according to the share of its xG+xA that's
   missing. See the caveats in `injuries.py`.

## How good is it?

**This season** (110 matches to 23 Nov 2026, walk-forward: refit before each
gameweek using only earlier matches; run without Understat history):

| | Model | Naive |
|---|---|---|
| Result (home/draw/away) right | 56/110 (51%) | |
| Exact score | 12/110 (11%) | |
| Score among the top 3 | 30% | |
| Log loss (lower is better) | 1.022 | 1.079 |

The naive figure is a forecast that uses only past seasons' average
home/draw/away rates. Football is very random: on past seasons this model gets
about half of results and about one exact score in nine. No tuning here is
likely to change that much.

## What was tested

All numbers below are log loss unless stated, lower is better, from goals-only
fits (they need only football-data.co.uk).

### The defense-constraint bug (fixed)

Earlier versions forced both attack *and* defense ratings to sum to zero. That
left no free scoring level: away goals were under-predicted, and the offset
leaked into old teams' ratings, which made the promoted-club baseline unstable.
Seven seasons (2019-20 to 2025-26), predicting from match 110:

| | Before | After |
|---|---|---|
| Log loss | 0.9970 | 0.9949 |
| Result accuracy | 51.6% | 52.0% |
| Exact score | 10.6% | 11.2% |
| Away goals per match (actual 1.33) | 1.24 | 1.29 |

Pre-season log loss also improved (1.0036 to 1.0027).

### Settings, re-checked after the fix

- **Decay rate** (7 seasons, pre-season and match 110 averaged): 0.0005 1.0024,
  0.001 1.0000, 0.0015 0.9989, **0.002 0.9988**, 0.003 1.0000, 0.0045 1.0032,
  0.0065 1.0091.
- **Training window** (6 seasons): 3 prior seasons 1.0032, 4 1.0044,
  **5 1.0028**, 6 1.0023. Five and six are effectively tied.
- **Promoted-club prior sd** (match 110): 0.1 0.9977, 0.15 0.9968,
  **0.3 0.9949**, 0.6 0.9943, 2.0 0.9946. Flat from 0.3 up.

### In-season updating (`midseason_backtest.py`)

Five seasons, train to match 110, score the other 270:

| Variant | All matches | Promoted club's matches (134) |
|---|---|---|
| Prior seasons only | 1.0053 | 0.9853 |
| + this season (promoted clubs left on baseline) | 0.9973 | 0.9855 |
| same, this season weighted x2 / x3 / x5 | 0.9977 / 1.0000 / 1.0058 | 0.9889 / 0.9925 / 0.9987 |
| + promoted clubs blended (sd 0.3, used) | **0.9930** | **0.9544** |

Using this season's results helps, blending promoted clubs' results helps more,
and extra weight on recent matches doesn't help.

### Season simulation (`calibrate_season.py`)

Seven seasons x 20 teams. "Coverage" is how often a team's real points fell
inside its 80% range (should be about 80%); CRPS is the error of the whole
points forecast.

| Rating uncertainty | Coverage pre-season / match 110 | CRPS pre-season / match 110 |
|---|---|---|
| none | 60% / 64% | 7.08 / 5.16 |
| sd 0.20 (used) | 76% / 81% | 6.75 / 5.01 |

Without it, the projection was badly overconfident. On title/top-4/relegation
Brier scores sd 0.20 was best pre-season and essentially tied at match 110
(0.0499 vs. 0.0497 for sd 0.15).

### Choosing which score to show (2,660 past matches)

| Rule | Exact hits | Shows 1-1 |
|---|---|---|
| Single likeliest score | 10.9% | 54% (real matches: 11%) |
| Likeliest score matching the predicted result | 9.0% | 0% |
| Expected goals, rounded | 10.4% | 30% |

The single likeliest score contradicted the predicted result in 55% of
matches, but forcing agreement costs accuracy. So the likeliest score is kept
and shown alongside the odds and the top 3 (which contain the real score 29.7%
of the time).

### Injury effect (`injury_effect.py`)

220 team-matches this season: how far a team's xG fell below a pre-season
model's expectation per 10% of its xG+xA missing. Minutes-based definition:
9.3% (90% interval 5.1 to 12.6). Strict "regulars who barely played": 7.9%
(1.0 to 13.5). `injuries.py` assumes 8.0% (a substitute replaces half the
output; xG+xA counts each chance twice, so the share is scaled by the measured
ratio). The assumption was set with 9 gameweeks of data; it still fits with 11.
This isn't a backtest: no free source keeps historical injury news.

### Older results, measured before the bug fix

These haven't been re-run since the fix and need Understat's history:

- **xG vs. goals:** on 2023-24 to 2025-26, the goals-only model (0.9984) matched
  the full xG+goals ensemble (0.9988). That's why running without Understat
  costs little. The ensemble had slightly beaten the xG-only model.
- **L2 shrinkage** and **per-team home advantage:** no consistent gain, so both
  are off.
- `backtest_2526.csv` and `backtest_2526_table.csv` may come from older
  versions of the model; rerun `backtest.py` before relying on them.

## Research tools

```bash
python backtest.py 2526 5 ensemble   # needs Understat; see the file for other modes
python midseason_backtest.py 110     # in-season updating
python calibrate_season.py           # season-simulation uncertainty
python injury_effect.py              # injury assumption vs. this season
```

## If Understat is unavailable

Completed seasons are cached in `data_cache/` (gitignored) after one
successful fetch, so a later outage doesn't matter. Without a cache, run
`python update.py --no-understat`: past seasons are then fit on actual goals,
this season's xG is still used, and the page says so.

## Limits and ideas not built

- Not modelled: defensive or goalkeeper absences, lineups, manager changes,
  mid-season transfers, rest days or European fixtures.
- **Player-level squad ratings** were left out on purpose: FPL only has this
  season plus earlier *Premier League* seasons, and there are no free past
  squad snapshots to test against. Understat's per-season player data could
  make it testable.
- Bookmaker odds are generally the strongest predictor, but using them means
  collecting odds near each kickoff.
- Test any change on past seasons before trusting it.
