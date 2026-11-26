"""
Full-season Monte Carlo projection.

Matches already played are locked in with their real results; only the
remaining fixtures are simulated, thousands of times, each from that
fixture's own score-probability grid. The final tables are then summarised
per team: points (mean and an 80% range), average finishing position, and the
chance of finishing champion, top 4, or bottom 3.

Rating uncertainty: the fitted ratings are estimates, and teams change during
a season. Treating them as exact makes the projection far too sure of itself.
So each simulated "world" first nudges every team's attack and defense by a
normal random amount (sd RATING_SD, in log goal-rate units). RATING_SD is
calibrated on past seasons by calibrate_season.py.

Run:
    python simulate_season.py     (runs the whole pipeline, see update.py)
"""

import math

import numpy as np
import pandas as pd

from model import MAX_GOALS

N_SIMS_DEFAULT = 20000
N_WORLDS = 500           # distinct draws of rating noise
RATING_SD = 0.20         # calibrate_season.py, 7 past seasons: best CRPS, and 80%
                         # ranges that cover ~76% (pre-season) / ~81% (match 110)
                         # of real outcomes, against 60-64% with no uncertainty
RELEGATION_SPOTS = 3
EUROPE_SPOTS = 4         # Champions League qualification places


def _score_grids(model, homes, aways, lam_scale, mu_scale):
    """Vectorised score_matrix: grids of shape (fixtures, goals, goals) for
    one world's per-fixture goal scales. Averages the ensemble's members."""
    members = [model.model_a, model.model_b] if hasattr(model, "model_a") else [model]
    goals = np.arange(MAX_GOALS + 1)
    factorials = np.array([math.factorial(g) for g in goals], dtype=float)
    total = 0.0
    for m in members:
        lam = np.array([np.exp(m._home_adv_for(h) + m.rating(h)[0] + m.rating(a)[1])
                        for h, a in zip(homes, aways)]) * lam_scale
        mu = np.array([np.exp(m.rating(a)[0] + m.rating(h)[1])
                       for h, a in zip(homes, aways)]) * mu_scale
        ph = np.exp(-lam)[:, None] * lam[:, None] ** goals / factorials
        pa = np.exp(-mu)[:, None] * mu[:, None] ** goals / factorials
        grid = ph[:, :, None] * pa[:, None, :]
        rho = m.params_["rho"]
        grid[:, 0, 0] *= 1 - lam * mu * rho
        grid[:, 0, 1] *= 1 + lam * rho
        grid[:, 1, 0] *= 1 + mu * rho
        grid[:, 1, 1] *= 1 - rho
        grid = np.clip(grid, 0, None)
        total = total + grid / grid.sum(axis=(1, 2), keepdims=True)
    return total / len(members)


def simulate_points(model, fixtures: pd.DataFrame, played: pd.DataFrame = None,
                    n_sims: int = N_SIMS_DEFAULT, rating_sd: float = RATING_SD, seed: int = 7):
    """Returns (teams, points, goal_diff, goals_for): arrays of shape
    (simulations, teams) for the final table of each simulated season."""
    rng = np.random.default_rng(seed)
    teams = sorted(set(fixtures["HomeTeam"]) | set(fixtures["AwayTeam"]))
    idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)

    n_worlds = N_WORLDS if rating_sd > 0 else 1
    per_world = max(1, n_sims // n_worlds)
    n_sims = per_world * n_worlds

    pts = np.zeros((n_sims, n_teams))
    gf = np.zeros((n_sims, n_teams))
    ga = np.zeros((n_sims, n_teams))

    # 1. lock in real results
    done = set()
    if played is not None:
        for r in played.itertuples():
            h, a = idx[r.HomeTeam], idx[r.AwayTeam]
            pts[:, h] += 3 if r.FTHG > r.FTAG else (1 if r.FTHG == r.FTAG else 0)
            pts[:, a] += 3 if r.FTAG > r.FTHG else (1 if r.FTHG == r.FTAG else 0)
            gf[:, h] += r.FTHG
            ga[:, h] += r.FTAG
            gf[:, a] += r.FTAG
            ga[:, a] += r.FTHG
            done.add((r.HomeTeam, r.AwayTeam))

    # 2. simulate everything else
    left = [(h, a) for h, a in zip(fixtures["HomeTeam"], fixtures["AwayTeam"]) if (h, a) not in done]
    if left:
        homes, aways = [h for h, _ in left], [a for _, a in left]
        hi = np.array([idx[h] for h in homes])
        ai = np.array([idx[a] for a in aways])
        size = MAX_GOALS + 1
        for w in range(n_worlds):
            att = rng.normal(0, rating_sd, n_teams) if rating_sd > 0 else np.zeros(n_teams)
            dfc = rng.normal(0, rating_sd, n_teams) if rating_sd > 0 else np.zeros(n_teams)
            grids = _score_grids(model, homes, aways,
                                 np.exp(att[hi] + dfc[ai]), np.exp(att[ai] + dfc[hi]))
            cdf = np.cumsum(grids.reshape(len(left), -1), axis=1)
            u = rng.random((per_world, len(left))) * cdf[:, -1]
            cell = (u[:, :, None] > cdf[None, :, :]).sum(axis=2)
            hg, ag = cell // size, cell % size
            rows = slice(w * per_world, (w + 1) * per_world)
            hp = np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
            ap = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
            for k in range(len(left)):
                pts[rows, hi[k]] += hp[:, k]
                pts[rows, ai[k]] += ap[:, k]
                gf[rows, hi[k]] += hg[:, k]
                ga[rows, hi[k]] += ag[:, k]
                gf[rows, ai[k]] += ag[:, k]
                ga[rows, ai[k]] += hg[:, k]

    return teams, pts, gf - ga, gf


def current_standings(teams, played: pd.DataFrame) -> pd.DataFrame:
    rows = {t: {"Played": 0, "Points": 0, "GD": 0, "GF": 0} for t in teams}
    for r in (played.itertuples() if played is not None else []):
        for team, scored, conceded in ((r.HomeTeam, r.FTHG, r.FTAG), (r.AwayTeam, r.FTAG, r.FTHG)):
            s = rows[team]
            s["Played"] += 1
            s["Points"] += 3 if scored > conceded else (1 if scored == conceded else 0)
            s["GD"] += scored - conceded
            s["GF"] += scored
    df = pd.DataFrame.from_dict(rows, orient="index")
    df = df.sort_values(["Points", "GD", "GF"], ascending=False)
    df["Current_Position"] = np.arange(1, len(df) + 1)
    return df


def simulate_season(model, fixtures: pd.DataFrame, played: pd.DataFrame = None,
                    n_sims: int = N_SIMS_DEFAULT, rating_sd: float = RATING_SD, seed: int = 7) -> pd.DataFrame:
    teams, pts, gd, gf = simulate_points(model, fixtures, played, n_sims, rating_sd, seed)
    n_teams = len(teams)

    # points, then goal difference, then goals scored
    sort_key = pts * 1_000_000 + gd * 1_000 + gf
    order = np.argsort(-sort_key, axis=1)
    position = np.empty_like(order)
    position[np.arange(len(pts))[:, None], order] = np.arange(1, n_teams + 1)[None, :]

    now = current_standings(teams, played).loc[teams]
    table = pd.DataFrame({
        "Team": teams,
        "Current_Position": now["Current_Position"].to_numpy(),
        "Played": now["Played"].to_numpy(),
        "Current_Points": now["Points"].to_numpy(),
        "Expected_Points": pts.mean(axis=0).round(1),
        "Points_Low": np.percentile(pts, 10, axis=0).round().astype(int),
        "Points_High": np.percentile(pts, 90, axis=0).round().astype(int),
        "Expected_GD": gd.mean(axis=0).round(1),
        "Expected_Position": position.mean(axis=0).round(2),
        "P_Title": (position == 1).mean(axis=0).round(4),
        "P_Top4": (position <= EUROPE_SPOTS).mean(axis=0).round(4),
        "P_Relegation": (position > n_teams - RELEGATION_SPOTS).mean(axis=0).round(4),
    })
    table = table.sort_values(["Expected_Points", "Expected_GD"], ascending=False).reset_index(drop=True)
    table.insert(0, "Projected_Rank", np.arange(1, n_teams + 1))
    return table


if __name__ == "__main__":
    from update import main
    main()
