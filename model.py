"""
Static Premier League Score Predictor
======================================
The core model: Dixon-Coles maximum-likelihood attack/defense ratings fit on
the completed seasons in TRAIN_SEASON_CODES plus this season's matches so far,
once on expected goals and once on actual goals, averaged.

Run the whole pipeline (predictions, projected table, track record, the next
gameweeks, site data) with:
    python update.py
"""

import datetime as dt
import math

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize

from fpl import fetch_fpl, schedule
from understat import fetch_understat_season

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TRAIN_SEASON_CODES = ["2122", "2223", "2324", "2425", "2526"]  # 2021-22 .. 2025-26
# ^ 5 seasons, not 3 -- backtest.py showed average log loss keeps improving
# as the training window grows (even with the exponential decay already
# down-weighting older seasons), monotonically through every window size
# tested (2 through 5 seasons).
CURRENT_SEASON_CODE = "2627"                    # 2026-27 (in progress)
BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"

XI = 0.002           # exponential time-decay rate (per day): best of 0.0005 to
                      # 0.0065 across seven backtested seasons (2019-20 to
                      # 2025-26); 0.0065, a commonly cited value, was worst
MAX_GOALS = 6         # truncate scoreline grid at 6-6

# Promoted clubs' ratings are pulled toward the 18th-place baseline with a
# Gaussian prior of this sd (prior_strength = 1 / (2 * sd^2)), so their own
# results this season are blended with the baseline rather than replacing it.
# midseason_backtest.py replayed five past seasons at match 90: sd 0.15, 0.3
# and 0.6 all beat the old all-or-nothing approach; 0.3 was best overall.
PROMOTED_PRIOR_SD = 0.3

COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]


# ---------------------------------------------------------------------------
# 1. Data ingestion
# ---------------------------------------------------------------------------

def load_season(code: str, want_xg: bool = False) -> pd.DataFrame:
    url = BASE_URL.format(code=code)
    raw = pd.read_csv(url)
    cols = COLS + ["HxG", "AxG"] if want_xg and "HxG" in raw.columns else COLS
    df = raw[cols].dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    df["SeasonCode"] = code
    if "HxG" not in df.columns:
        df["HxG"] = np.nan
        df["AxG"] = np.nan
    return df


def understat_year_for_code(code: str) -> int:
    return int("20" + code[:2])


def attach_understat_xg(df: pd.DataFrame, code: str) -> pd.DataFrame:
    """Merge in Understat's per-match xG for both sides, matched on the
    (HomeTeam, AwayTeam) pair -- each pair occurs at most once per season in
    a given venue order, so no date join is needed (and Understat's kickoff
    timestamps aren't guaranteed to line up with football-data.co.uk's)."""
    xg = fetch_understat_season(understat_year_for_code(code))
    xg = xg[xg["Played"]][["HomeTeam", "AwayTeam", "HxG", "AxG"]]
    merged = df.drop(columns=["HxG", "AxG"]).merge(
        xg, on=["HomeTeam", "AwayTeam"], how="left"
    )
    missing = merged["HxG"].isna().sum()
    if missing:
        print(f"  warning: {missing}/{len(merged)} matches in {code} have no Understat xG match")
    return merged


def load_history(use_understat: bool = True) -> pd.DataFrame:
    """The completed training seasons. Their xG comes from Understat; with
    use_understat=False the HxG/AxG columns stay empty, so the xG-fit model
    falls back to actual goals for these seasons."""
    frames = []
    for code in TRAIN_SEASON_CODES:
        season_df = load_season(code)
        if use_understat:
            season_df = attach_understat_xg(season_df, code)
        frames.append(season_df)
    return pd.concat(frames, ignore_index=True).sort_values("Date").reset_index(drop=True)


def load_current_season() -> pd.DataFrame:
    """This season's played matches (football-data.co.uk includes their xG)."""
    df = load_season(CURRENT_SEASON_CODE, want_xg=True)
    return df.sort_values("Date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Season standings (used to find each season's 18th-place team, for the
#    promoted-team baseline rating)
# ---------------------------------------------------------------------------

def season_table(season_df: pd.DataFrame) -> pd.DataFrame:
    """Return final standings (Pts, GD, GF) for one season's match data,
    sorted best-to-worst (index 0 = champions, index 19 = 20th place)."""
    teams = sorted(set(season_df["HomeTeam"]) | set(season_df["AwayTeam"]))
    pts = {t: 0 for t in teams}
    gf = {t: 0 for t in teams}
    ga = {t: 0 for t in teams}

    for _, row in season_df.iterrows():
        h, a, hg, ag = row["HomeTeam"], row["AwayTeam"], row["FTHG"], row["FTAG"]
        gf[h] += hg
        ga[h] += ag
        gf[a] += ag
        ga[a] += hg
        if hg > ag:
            pts[h] += 3
        elif hg < ag:
            pts[a] += 3
        else:
            pts[h] += 1
            pts[a] += 1

    table = pd.DataFrame({
        "Team": teams,
        "Pts": [pts[t] for t in teams],
        "GD": [gf[t] - ga[t] for t in teams],
        "GF": [gf[t] for t in teams],
    })
    table = table.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
    return table


# ---------------------------------------------------------------------------
# 3. Dixon-Coles model
# ---------------------------------------------------------------------------

class DixonColes:
    def __init__(self, teams, team_home_adv: bool = False):
        self.teams = list(teams)
        self.n = len(self.teams)
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.params_ = None  # dict: att, def, home_adv, rho
        self.team_home_adv = team_home_adv  # per-team home advantage instead of one league-wide value

    @staticmethod
    def _tau(x, y, lam, mu, rho):
        if x == 0 and y == 0:
            return 1 - lam * mu * rho
        elif x == 0 and y == 1:
            return 1 + lam * rho
        elif x == 1 and y == 0:
            return 1 + mu * rho
        elif x == 1 and y == 1:
            return 1 - rho
        return 1.0

    def _unpack(self, x):
        """Parameter vector layout: n-1 free attack ratings, n defense ratings,
        home advantage [, n-1 per-team home offsets], rho.

        Only attack is constrained (sum(att) = 0), which is all identifiability
        needs. Defense must stay free: its average is the league's overall
        scoring level. Constraining both to sum to zero (an earlier bug) left
        no intercept, so away goals were under-predicted and the offset got
        absorbed into the ratings of old, lightly weighted teams."""
        n = self.n
        att_free = x[0:n - 1]
        att = np.append(att_free, -att_free.sum())  # last team: sum(att) = 0
        deff = x[n - 1:2 * n - 1]
        h = 2 * n - 1  # index of the home advantage term

        if self.team_home_adv:
            offset_free = x[h + 1:h + n]
            offset = np.append(offset_free, -offset_free.sum())
            home_adv = x[h] + offset  # per-team, averaging to the base value
        else:
            home_adv = x[h]  # single league-wide value
        rho = x[-1]
        return att, deff, home_adv, rho

    def _neg_log_likelihood(self, x, home_idx, away_idx, hg_fit, ag_fit, hg_actual, ag_actual, weights, l2,
                            prior=None, prior_strength=0.0):
        att, deff, home_adv, rho = self._unpack(x)

        home_adv_term = home_adv[home_idx] if self.team_home_adv else home_adv
        log_lam = home_adv_term + att[home_idx] + deff[away_idx]
        log_mu = att[away_idx] + deff[home_idx]
        lam = np.exp(log_lam)
        mu = np.exp(log_mu)

        # Poisson-style loss (unnormalized, factorial terms dropped) driving
        # attack/defense/home-advantage. hg_fit/ag_fit is xG when available
        # (a smoother, less score-noisy target than the actual final score)
        # falling back to actual goals otherwise.
        ll = hg_fit * log_lam - lam + ag_fit * log_mu - mu

        # Dixon-Coles low-score correction: this corrects a real discrete-
        # scoreline effect (0-0/1-0/0-1/1-1 are more/less common than
        # independent Poisson predicts), so it's evaluated against the
        # *actual* final score, not xG -- xG values are essentially never
        # exactly 0 or 1, which would make the correction a no-op.
        # (vectorised form of _tau: this runs thousands of times per fit)
        tau = np.ones_like(lam)
        low = (hg_actual <= 1) & (ag_actual <= 1)
        m00 = low & (hg_actual == 0) & (ag_actual == 0)
        m01 = low & (hg_actual == 0) & (ag_actual == 1)
        m10 = low & (hg_actual == 1) & (ag_actual == 0)
        m11 = low & (hg_actual == 1) & (ag_actual == 1)
        tau[m00] = 1 - lam[m00] * mu[m00] * rho
        tau[m01] = 1 + lam[m01] * rho
        tau[m10] = 1 + mu[m10] * rho
        tau[m11] = 1 - rho
        tau = np.clip(tau, 1e-10, None)  # guard against invalid rho region
        ll = ll + np.log(tau)

        nll = -np.sum(weights * ll)

        # L2 shrinkage of attack/defense toward the league-average team (0).
        # With a decayed effective sample size, plain MLE can chase noise
        # for teams with fewer heavily-weighted matches; this pulls extreme
        # ratings back in, trading a little bias for less variance.
        if l2 > 0:
            nll += l2 * (np.sum(att ** 2) + np.sum((deff - deff.mean()) ** 2))

        # Gaussian prior pulling specific teams toward given (att, def) values
        # -- used for promoted clubs, whose own few matches are blended with
        # the generic 18th-place baseline instead of replacing it outright.
        if prior is not None and prior_strength > 0:
            p_idx, att0, def0 = prior
            nll += prior_strength * (np.sum((att[p_idx] - att0) ** 2) + np.sum((deff[p_idx] - def0) ** 2))

        return nll

    def fit(self, matches: pd.DataFrame, as_of: dt.datetime, xi: float = XI, use_xg: bool = True, l2: float = 0.0,
            extra_weight=None, prior=None, prior_strength: float = 0.0):
        """extra_weight: optional per-match multiplier (aligned with `matches`)
        on top of the time decay. prior: optional {team: (att0, def0)} with
        prior_strength -- a Gaussian pull of those teams' ratings toward the
        given values (strength = 1 / (2 * sigma^2) for a prior sd of sigma)."""
        home_idx = matches["HomeTeam"].map(self.idx).to_numpy()
        away_idx = matches["AwayTeam"].map(self.idx).to_numpy()
        hg_actual = matches["FTHG"].to_numpy()
        ag_actual = matches["FTAG"].to_numpy()
        if use_xg:
            # Use xG as the attack/defense fitting target where we have it,
            # falling back to the actual score for any match that lacks it.
            hg_fit = matches["HxG"].fillna(matches["FTHG"]).to_numpy()
            ag_fit = matches["AxG"].fillna(matches["FTAG"]).to_numpy()
        else:
            hg_fit, ag_fit = hg_actual, ag_actual

        days_ago = (as_of - matches["Date"]).dt.days.to_numpy().astype(float)
        days_ago = np.clip(days_ago, 0, None)
        weights = np.exp(-xi * days_ago)
        if extra_weight is not None:
            weights = weights * np.asarray(extra_weight, dtype=float)

        prior_arrays = None
        if prior:
            teams_in = [t for t in prior if t in self.idx]
            prior_arrays = (
                np.array([self.idx[t] for t in teams_in]),
                np.array([prior[t][0] for t in teams_in]),
                np.array([prior[t][1] for t in teams_in]),
            )

        n = self.n
        n_ratings = 2 * n - 1  # n-1 free attack + n defense (see _unpack)
        x0 = np.zeros(n_ratings + (n if self.team_home_adv else 1) + 1)
        x0[n_ratings] = 0.25   # home_adv (base, if per-team) start; rho starts at 0

        offsets = [(-1.5, 1.5)] * (n - 1) if self.team_home_adv else []
        bounds = [(-3, 3)] * n_ratings + [(-2, 2)] + offsets + [(-0.4, 0.4)]

        res = minimize(
            self._neg_log_likelihood,
            x0,
            args=(home_idx, away_idx, hg_fit, ag_fit, hg_actual, ag_actual, weights, l2,
                  prior_arrays, prior_strength),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 1000, "maxfun": 50000, "ftol": 1e-10},
        )
        if not res.success:
            raise RuntimeError(f"Optimization failed: {res.message}")

        att, deff, home_adv, rho = self._unpack(res.x)
        self.params_ = {
            "att": dict(zip(self.teams, att)),
            "def": dict(zip(self.teams, deff)),
            "home_adv": dict(zip(self.teams, home_adv)) if self.team_home_adv else float(home_adv),
            "rho": float(rho),
        }
        return self

    def rating(self, team):
        return self.params_["att"][team], self.params_["def"][team]

    def _home_adv_for(self, team):
        return self.params_["home_adv"][team] if self.team_home_adv else self.params_["home_adv"]

    def score_matrix(self, home_team, away_team, max_goals=MAX_GOALS, lam_scale=1.0, mu_scale=1.0):
        """lam_scale / mu_scale multiply the home / away expected goals before
        the grid is built (used for situational adjustments such as injuries)."""
        att_h, def_h = self.rating(home_team)
        att_a, def_a = self.rating(away_team)
        home_adv = self._home_adv_for(home_team)
        rho = self.params_["rho"]

        lam = np.exp(home_adv + att_h + def_a) * lam_scale
        mu = np.exp(att_a + def_h) * mu_scale

        goals = np.arange(0, max_goals + 1)
        factorials = np.array([math.factorial(g) for g in goals])
        p_home = np.exp(-lam) * lam ** goals / factorials
        p_away = np.exp(-mu) * mu ** goals / factorials
        matrix = np.outer(p_home, p_away)

        for x in (0, 1):
            for y in (0, 1):
                matrix[x, y] *= self._tau(x, y, lam, mu, rho)

        matrix = np.clip(matrix, 0, None)
        matrix /= matrix.sum()
        return matrix, lam, mu


class EnsembleModel:
    """Averages two fitted DixonColes models' score matrices (elementwise,
    renormalized). Backtesting (backtest.py's `ensemble` mode) showed the
    xG-fit and goals-fit models make different kinds of mistakes -- xG edges
    out on hard accuracy, goals-fit is slightly better calibrated -- and
    averaging them beat either alone on log loss/Brier in every backtested
    season. Exposes the same score_matrix(home, away) interface as
    DixonColes so it's a drop-in replacement everywhere a model is used."""

    def __init__(self, model_a: DixonColes, model_b: DixonColes):
        self.model_a = model_a
        self.model_b = model_b

    def score_matrix(self, home_team, away_team, max_goals=MAX_GOALS, lam_scale=1.0, mu_scale=1.0):
        matrix_a, lam_a, mu_a = self.model_a.score_matrix(home_team, away_team, max_goals, lam_scale, mu_scale)
        matrix_b, lam_b, mu_b = self.model_b.score_matrix(home_team, away_team, max_goals, lam_scale, mu_scale)
        matrix = (matrix_a + matrix_b) / 2
        matrix /= matrix.sum()
        return matrix, (lam_a + lam_b) / 2, (mu_a + mu_b) / 2


# ---------------------------------------------------------------------------
# 4. Promoted-team baseline ratings (18th-place historical average)
# ---------------------------------------------------------------------------

def eighteenth_place_baseline(training_data: pd.DataFrame, model: DixonColes, new_teams=None):
    """Average the fitted (att, def) of the team that finished 18th in each
    training season, to use as a baseline for teams with no recent top-flight
    data (freshly promoted clubs). If the model uses per-team home advantage
    and `new_teams` is given, also assigns those teams the averaged 18th-
    place home-advantage value (there'd otherwise be no home_adv entry for
    them at all)."""
    atts, defs, homes = [], [], []
    for code in training_data["SeasonCode"].unique():
        season_df = training_data[training_data["SeasonCode"] == code]
        if len(season_df) < 300:  # skip a partial in-progress season
            continue
        table = season_table(season_df)
        eighteenth = table.iloc[17]["Team"]  # 0-indexed: 18th place
        a, d = model.rating(eighteenth)
        atts.append(a)
        defs.append(d)
        if model.team_home_adv:
            homes.append(model.params_["home_adv"][eighteenth])

    if model.team_home_adv and new_teams:
        base_home = float(np.mean(homes))
        for t in new_teams:
            model.params_["home_adv"][t] = base_home

    return float(np.mean(atts)), float(np.mean(defs))


# ---------------------------------------------------------------------------
# 5. Real fixture list (live official schedule; local snapshot as fallback)
# ---------------------------------------------------------------------------

FIXTURES_FILE = "fixtures_2026_27_raw.json"

# Maps the fixture-list source's team slugs to football-data.co.uk's team
# names (the names our fitted model's ratings are keyed on).
SLUG_TO_TEAM = {
    "afc-bournemouth": "Bournemouth",
    "arsenal": "Arsenal",
    "aston-villa": "Aston Villa",
    "brentford": "Brentford",
    "brighton-and-hove-albion": "Brighton",
    "chelsea": "Chelsea",
    "coventry-city": "Coventry",
    "crystal-palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "hull-city": "Hull",
    "ipswich-town": "Ipswich",
    "leeds-united": "Leeds",
    "liverpool": "Liverpool",
    "manchester-city": "Man City",
    "manchester-united": "Man United",
    "newcastle-united": "Newcastle",
    "nottingham-forest": "Nott'm Forest",
    "sunderland": "Sunderland",
    "tottenham-hotspur": "Tottenham",
}


def load_real_fixtures() -> pd.DataFrame:
    """The official 380 fixtures with current gameweeks and dates, live from
    the FPL API (so TV reschedules and postponements are picked up). Falls
    back to the snapshot saved in September if the API is unreachable."""
    try:
        return schedule(*fetch_fpl())
    except requests.RequestException as e:
        print(f"  warning: FPL schedule unavailable ({e}); using the September snapshot, "
              f"whose dates may be out of date")
        return load_snapshot_fixtures()


def load_snapshot_fixtures(path: str = FIXTURES_FILE) -> pd.DataFrame:
    with open(path) as f:
        raw = pd.DataFrame(pd.read_json(f))
    raw["HomeTeam"] = raw["home"].map(SLUG_TO_TEAM)
    raw["AwayTeam"] = raw["away"].map(SLUG_TO_TEAM)
    if raw["HomeTeam"].isna().any() or raw["AwayTeam"].isna().any():
        unmapped = set(raw.loc[raw["HomeTeam"].isna(), "home"]) | set(
            raw.loc[raw["AwayTeam"].isna(), "away"]
        )
        raise ValueError(f"Unmapped team slug(s) in fixture file: {unmapped}")

    fixtures = raw.rename(columns={"week": "Gameweek", "date": "Date"})
    fixtures["Date"] = pd.to_datetime(fixtures["Date"])
    fixtures["Kickoff"] = None
    fixtures = fixtures[["Gameweek", "Date", "Kickoff", "HomeTeam", "AwayTeam"]]
    fixtures = fixtures.sort_values(["Gameweek", "Date"]).reset_index(drop=True)
    return fixtures


# ---------------------------------------------------------------------------
# 6. The fitting procedure and prediction helpers
# ---------------------------------------------------------------------------

def fit_season_models(history: pd.DataFrame, current: pd.DataFrame, season_teams,
                      variants=(True, False)):
    """THE production fitting procedure, shared by the live predictions, the
    walk-forward track record and the season-simulation calibration, so all
    three are the same model. `history` is completed seasons, `current` this
    season's matches played so far (may be empty). variants lists the use_xg
    flags to fit; two are returned as an EnsembleModel.

    Pass 1 fits the clubs that have history. If the season has clubs without
    any (fresh promotions), their 18th-place baseline is derived from that
    fit; once they've played, pass 2 refits everything with their own results,
    each rating pulled toward the baseline by a Gaussian prior."""
    historical = sorted(set(history["HomeTeam"]) | set(history["AwayTeam"]))
    new_teams = sorted(set(season_teams) - set(historical))
    known = current["HomeTeam"].isin(historical) & current["AwayTeam"].isin(historical)

    pass1 = pd.concat([history, current[known]], ignore_index=True)
    as_of = pass1["Date"].max() + pd.Timedelta(days=1)

    fitted = []
    for use_xg in variants:
        m = DixonColes(historical).fit(pass1, as_of=as_of, xi=XI, use_xg=use_xg)
        if new_teams:
            # from completed seasons only: a part-played table has no 18th place
            base_att, base_def = eighteenth_place_baseline(history, m, new_teams)
            if (~known).any():
                everything = pd.concat([history, current], ignore_index=True)
                m = DixonColes(historical + new_teams).fit(
                    everything, as_of=everything["Date"].max() + pd.Timedelta(days=1),
                    xi=XI, use_xg=use_xg,
                    prior={t: (base_att, base_def) for t in new_teams},
                    prior_strength=1 / (2 * PROMOTED_PRIOR_SD ** 2))
            else:
                for t in new_teams:
                    m.params_["att"][t], m.params_["def"][t] = base_att, base_def
                    m.teams.append(t)
        fitted.append(m)

    model = EnsembleModel(*fitted) if len(fitted) == 2 else fitted[0]
    return model, new_teams


def predict_fixture(model, home, away, lam_scale=1.0, mu_scale=1.0, top_n=3) -> dict:
    """Expected goals, outcome probabilities, the single most likely score and
    the top few scorelines with their probabilities."""
    matrix, lam, mu = model.score_matrix(home, away, lam_scale=lam_scale, mu_scale=mu_scale)
    order = np.argsort(matrix, axis=None)[::-1][:top_n]
    top = [(f"{i}-{j}", float(matrix[i, j]))
           for i, j in (np.unravel_index(k, matrix.shape) for k in order)]
    return {
        "xh": float(lam), "xa": float(mu),
        "p_home": float(np.tril(matrix, -1).sum()),
        "p_draw": float(np.trace(matrix)),
        "p_away": float(np.triu(matrix, 1).sum()),
        "score": top[0][0],
        "top_scores": top,
    }


def describe(pred: dict, home: str, away: str) -> str:
    """One plain-English line. The outcome odds and the likeliest scores are
    stated separately because a single scoreline can't carry both: 1-1 is often
    the likeliest exact score even when one side is clearly favoured."""
    outcomes = [(pred["p_home"], f"{home} {pred['p_home']:.0%} to win"),
                (pred["p_away"], f"{away} {pred['p_away']:.0%} to win"),
                (pred["p_draw"], f"draw {pred['p_draw']:.0%}")]
    scores = ", ".join(f"{sc} ({p:.0%})" for sc, p in pred["top_scores"])
    return f"{max(outcomes)[1]}; likeliest scores {scores}"


# ---------------------------------------------------------------------------
# 7. Loading everything the weekly pipeline needs
# ---------------------------------------------------------------------------

def load_data(use_understat: bool = True):
    """(history, current, fixtures, season_teams).

    use_understat=False is for when Understat is unavailable: past seasons
    then have no xG, so the xG-fit half trains on actual goals for them (and
    on xG for this season). On past seasons a goals-only model scored about
    the same as the full ensemble, so the cost is small, but the outputs
    record which mode produced them."""
    try:
        history = load_history(use_understat)
    except ConnectionError as e:
        raise SystemExit(f"{e}\n\nUnderstat is unavailable. Re-run with --no-understat to use "
                         f"actual goals for past seasons (this season's xG is still used).")
    current = load_current_season()
    fixtures = load_real_fixtures()
    season_teams = sorted(set(fixtures["HomeTeam"]) | set(fixtures["AwayTeam"]))
    if len(season_teams) != 20:
        raise ValueError(f"Expected 20 teams in the fixture list, found {len(season_teams)}")
    unknown = set(zip(current["HomeTeam"], current["AwayTeam"])) - set(
        zip(fixtures["HomeTeam"], fixtures["AwayTeam"]))
    if unknown:
        raise ValueError(f"Results that aren't in the fixture list: {unknown}")
    return history, current, fixtures, season_teams


if __name__ == "__main__":
    # `python model.py` runs the whole weekly pipeline (see update.py)
    from update import main
    main()
