"""
Calibrate the season simulation's rating uncertainty (RATING_SD) on past
seasons.

For each past season, project the final table (a) before it starts and (b)
after 110 matches, using only what was known then, and compare the projected
points distribution with what really happened:

  80% coverage  how often a team's real final points land inside its 10th-90th
                percentile range. A trustworthy projection scores about 80%.
  CRPS          error of the whole points distribution (in points, lower is
                better); rewards being both accurate and honestly uncertain.
  Brier         accuracy of the title / top-4 / relegation percentages
                (lower is better).

Uses the goals-fit model so it needs only football-data.co.uk.

Run:
    python calibrate_season.py
"""

import warnings

import numpy as np
import pandas as pd

from backtest import season_codes_before
from model import fit_season_models, load_season, season_table
from simulate_season import EUROPE_SPOTS, RELEGATION_SPOTS, simulate_points

TARGETS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]
ORIGINS = [0, 110]
SDS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]


def crps(samples, actual):
    """Continuous ranked probability score from samples (1-D arrays)."""
    x = np.sort(samples)
    n = len(x)
    spread = 2 * np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / (n * n)
    return np.abs(x - actual).mean() - 0.5 * spread


def main():
    warnings.filterwarnings("ignore", message="Could not infer format")
    results = {(o, sd): [] for o in ORIGINS for sd in SDS}
    for target in TARGETS:
        history = pd.concat([load_season(c) for c in season_codes_before(target, 5)], ignore_index=True)
        season = load_season(target).sort_values("Date").reset_index(drop=True)
        teams = sorted(set(season["HomeTeam"]) | set(season["AwayTeam"]))
        final = season_table(season).set_index("Team")
        final["Rank"] = np.arange(1, 21)
        for origin in ORIGINS:
            played = season.iloc[:origin]
            model, _ = fit_season_models(history, played, teams, variants=(False,))
            for sd in SDS:
                names, pts, gd, gf = simulate_points(model, season, played, n_sims=20000, rating_sd=sd)
                key = pts * 1_000_000 + gd * 1_000 + gf
                pos = (-key).argsort(axis=1).argsort(axis=1) + 1
                for i, t in enumerate(names):
                    actual_pts, actual_rank = final.loc[t, "Pts"], final.loc[t, "Rank"]
                    lo, hi = np.percentile(pts[:, i], [10, 90])
                    brier = np.mean([
                        ((pos[:, i] == 1).mean() - (actual_rank == 1)) ** 2,
                        ((pos[:, i] <= EUROPE_SPOTS).mean() - (actual_rank <= EUROPE_SPOTS)) ** 2,
                        ((pos[:, i] > 20 - RELEGATION_SPOTS).mean() - (actual_rank > 20 - RELEGATION_SPOTS)) ** 2,
                    ])
                    results[(origin, sd)].append((lo <= actual_pts <= hi, crps(pts[:, i], actual_pts),
                                                  brier, abs(pts[:, i].mean() - actual_pts)))
        print(f"  done {target}")

    for origin in ORIGINS:
        label = "before the season" if origin == 0 else f"after {origin} matches"
        print(f"\nProjected {label}  ({len(TARGETS)} seasons x 20 teams)")
        print(f"  {'rating_sd':>9}{'80% coverage':>15}{'CRPS':>8}{'Brier':>9}{'mean |pts error|':>19}")
        for sd in SDS:
            r = np.array(results[(origin, sd)], dtype=float)
            print(f"  {sd:>9.2f}{r[:, 0].mean():>14.0%}{r[:, 1].mean():>8.2f}{r[:, 2].mean():>9.4f}{r[:, 3].mean():>16.1f}")


if __name__ == "__main__":
    main()
