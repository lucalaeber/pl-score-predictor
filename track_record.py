"""
Walk-forward track record: what the model predicted before each gameweek,
checked against what actually happened.

For every gameweek played so far, the production model is refit using only
matches played before that gameweek kicked off, then asked to predict it. So
every prediction is honest (the model never saw the result it's graded on),
and it's the same model and updating routine that produces the forecasts for
upcoming matches.

(One thing it can't recreate: past injury news. These are the un-adjusted
predictions.)

Run:
    python track_record.py     (runs the whole pipeline, see update.py)
"""

import pandas as pd

from backtest import compute_match_metrics
from model import fit_season_models, predict_fixture


def result_of(home_goals, away_goals) -> str:
    return "H" if home_goals > away_goals else ("A" if away_goals > home_goals else "D")


def walk_forward(history: pd.DataFrame, current: pd.DataFrame, fixtures: pd.DataFrame,
                 season_teams) -> pd.DataFrame:
    played = current.merge(fixtures[["Gameweek", "HomeTeam", "AwayTeam"]],
                           on=["HomeTeam", "AwayTeam"], how="left", validate="one_to_one")
    rows = []
    for gameweek, matches in played.groupby("Gameweek"):
        before = current[current["Date"] < matches["Date"].min()]
        model, _ = fit_season_models(history, before, season_teams)
        for r in matches.sort_values("Date").itertuples():
            p = predict_fixture(model, r.HomeTeam, r.AwayTeam)
            actual = f"{r.FTHG}-{r.FTAG}"
            odds = {"H": p["p_home"], "D": p["p_draw"], "A": p["p_away"]}
            rows.append({
                "Gameweek": int(gameweek),
                "Date": r.Date.date().isoformat(),
                "HomeTeam": r.HomeTeam, "AwayTeam": r.AwayTeam,
                "ActualScore": actual, "PredictedScore": p["score"],
                "ActualResult": result_of(r.FTHG, r.FTAG), "PredictedResult": max(odds, key=odds.get),
                "P_Home": p["p_home"], "P_Draw": p["p_draw"], "P_Away": p["p_away"],
                "ExpectedHomeGoals": p["xh"], "ExpectedAwayGoals": p["xa"],
                "Top_Scores": p["top_scores"],
                "Top3_Hit": actual in [s for s, _ in p["top_scores"]],
                "Matches_Known": len(before),
            })
    return pd.DataFrame(rows)


def summarise(record: pd.DataFrame, history: pd.DataFrame) -> dict:
    """Accuracy against a naive baseline that only knows past seasons' average
    home/draw/away rates."""
    m = compute_match_metrics(record, history)
    m["top3_acc"] = float(record["Top3_Hit"].mean())
    m["result_hits"] = int((record["PredictedResult"] == record["ActualResult"]).sum())
    m["exact_hits"] = int((record["PredictedScore"] == record["ActualScore"]).sum())
    return m


if __name__ == "__main__":
    from update import main
    main()
