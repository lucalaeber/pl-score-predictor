"""
The weekly update: one command that brings everything up to date.

    python update.py                  # normal run
    python update.py --no-understat   # if Understat is unavailable
    python update.py --weeks 8        # look further ahead (default 6)

It refits on every result so far and writes:
    predictions_2026_2027.csv      all 380 fixtures. Played ones show what the
                                   model predicted BEFORE that gameweek, next
                                   to the real score; the rest use today's model.
    projected_table_2026_2027.csv  real results locked in, the rest simulated
    track_record_2026_2027.csv     walk-forward accuracy so far
    outlook_2026_2027.csv          the next gameweeks, with and without the
                                   injury/suspension adjustment
    site/*.json                    the data behind site/index.html
"""

import argparse
import datetime as dt
import json
import warnings

import pandas as pd

from fpl import fetch_fpl
from injuries import Availability, goal_scale
from model import (TRAIN_SEASON_CODES, describe, fit_season_models, load_data,
                   predict_fixture)
from simulate_season import N_SIMS_DEFAULT, RATING_SD, simulate_season
from teams import CODES
from track_record import summarise, walk_forward


def pct(x, digits=1):
    return round(float(x) * 100, digits)


def compact(p: dict) -> dict:
    """A prediction in the shape the site reads."""
    return {"score": p["score"], "xh": round(p["xh"], 2), "xa": round(p["xa"], 2),
            "ph": pct(p["p_home"]), "pd": pct(p["p_draw"]), "pa": pct(p["p_away"]),
            "top": [[s, pct(v)] for s, v in p["top_scores"]]}


def write_json(name, payload):
    with open(f"site/{name}", "w") as f:
        json.dump(payload, f, separators=(",", ":"))


def build_predictions(model, fixtures, current, record, new_teams):
    actual = {(r.HomeTeam, r.AwayTeam): f"{r.FTHG}-{r.FTAG}" for r in current.itertuples()}
    before = {(r.HomeTeam, r.AwayTeam): r for r in record.itertuples()}
    csv_rows, site_rows = [], []
    for f in fixtures.itertuples():
        key = (f.HomeTeam, f.AwayTeam)
        played = key in actual
        if played:   # what was predicted before that gameweek, not hindsight
            r = before[key]
            p = {"xh": r.ExpectedHomeGoals, "xa": r.ExpectedAwayGoals, "score": r.PredictedScore,
                 "p_home": r.P_Home, "p_draw": r.P_Draw, "p_away": r.P_Away,
                 "top_scores": r.Top_Scores}
        else:
            p = predict_fixture(model, *key)
        date = f.Date.date().isoformat() if pd.notna(f.Date) else ""
        csv_rows.append({
            "Gameweek": f.Gameweek, "Date": date, "HomeTeam": f.HomeTeam, "AwayTeam": f.AwayTeam,
            "Status": "played" if played else "upcoming", "Actual_Score": actual.get(key, ""),
            "Expected_Home_Goals": round(p["xh"], 3), "Expected_Away_Goals": round(p["xa"], 3),
            "Most_Likely_Score": p["score"],
            "P_Home": round(p["p_home"], 4), "P_Draw": round(p["p_draw"], 4), "P_Away": round(p["p_away"], 4),
            "Top_3_Scores": "; ".join(f"{s} {v:.0%}" for s, v in p["top_scores"]),
            "Summary": describe(p, *key),
        })
        site_rows.append({
            "gw": int(f.Gameweek), "date": date, "h": f.HomeTeam, "a": f.AwayTeam,
            "hc": CODES[f.HomeTeam], "ac": CODES[f.AwayTeam],
            "hb": f.HomeTeam in new_teams, "ab": f.AwayTeam in new_teams,
            "played": played, "actual": actual.get(key), **compact(p),
        })
    pd.DataFrame(csv_rows).to_csv("predictions_2026_2027.csv", index=False)
    write_json("predictions.json", site_rows)


def build_table(table, new_teams):
    table = table.assign(Newly_Promoted=table["Team"].isin(new_teams))
    table.to_csv("projected_table_2026_2027.csv", index=False)
    write_json("table.json", [{
        "rank": int(r.Projected_Rank), "team": r.Team, "code": CODES[r.Team],
        "now_pos": int(r.Current_Position), "played": int(r.Played), "now_pts": int(r.Current_Points),
        "pts": round(float(r.Expected_Points), 1), "lo": int(r.Points_Low), "hi": int(r.Points_High),
        "gd": round(float(r.Expected_GD), 1), "pos": round(float(r.Expected_Position), 2),
        "title": pct(r.P_Title), "top4": pct(r.P_Top4), "releg": pct(r.P_Relegation),
        "new": bool(r.Newly_Promoted),
    } for r in table.itertuples()])


def build_track_record(record, history):
    m = summarise(record, history)
    out = record.assign(Top_Scores=record["Top_Scores"].map(
        lambda t: "; ".join(f"{s} {v:.0%}" for s, v in t)))
    out.drop(columns="Matches_Known").to_csv("track_record_2026_2027.csv", index=False)
    write_json("track_record.json", {
        "summary": {
            "n": int(m["n"]), "result_hits": m["result_hits"], "exact_hits": m["exact_hits"],
            "result_acc": pct(m["result_acc"]), "naive_result_acc": pct(record["ActualResult"].eq("H").mean()),
            "exact_acc": pct(m["exact_acc"]), "top3_acc": pct(m["top3_acc"]),
            "log_loss": round(float(m["log_loss"]), 3), "naive_log_loss": round(float(m["naive_log_loss"]), 3),
            "gws_covered": sorted(int(g) for g in record["Gameweek"].unique()),
        },
        "matches": [{
            "gw": int(r.Gameweek), "date": r.Date, "h": r.HomeTeam, "a": r.AwayTeam,
            "hc": CODES[r.HomeTeam], "ac": CODES[r.AwayTeam],
            "actual": r.ActualScore, "pred": r.PredictedScore,
            "exact_hit": r.ActualScore == r.PredictedScore,
            "result_hit": r.ActualResult == r.PredictedResult, "top3_hit": bool(r.Top3_Hit),
            "ph": pct(r.P_Home), "pd": pct(r.P_Draw), "pa": pct(r.P_Away),
        } for r in record.itertuples()],
    })
    return m


def build_outlook(model, fixtures, current, n_weeks, now):
    bootstrap, _ = fetch_fpl()
    availability = Availability(bootstrap)
    current_event = next((e["id"] for e in bootstrap["events"] if e["is_current"]), None)

    done = set(zip(current["HomeTeam"], current["AwayTeam"]))
    kickoff = pd.to_datetime(fixtures["Kickoff"], utc=True)
    unplayed = pd.Series([(h, a) not in done for h, a in zip(fixtures["HomeTeam"], fixtures["AwayTeam"])],
                         index=fixtures.index)
    upcoming = fixtures[unplayed & (fixtures["Gameweek"] > 0) & ~(kickoff < now)]
    weeks = sorted(upcoming["Gameweek"].unique())[:n_weeks]

    csv_rows, site_weeks = [], []
    for ahead, gw in enumerate(weeks):
        site_fixtures = []
        for f in upcoming[upcoming["Gameweek"] == gw].itertuples():
            day = f.Date.date()
            this_round = ahead == 0 and gw == current_event
            hm, hp = availability.missing(f.HomeTeam, ahead, day, this_round)
            am, ap = availability.missing(f.AwayTeam, ahead, day, this_round)
            base = predict_fixture(model, f.HomeTeam, f.AwayTeam)
            adj = predict_fixture(model, f.HomeTeam, f.AwayTeam,
                                  lam_scale=goal_scale(hm, availability.sens),
                                  mu_scale=goal_scale(am, availability.sens))
            csv_rows.append({
                "Gameweek": int(gw), "Date": day.isoformat(), "HomeTeam": f.HomeTeam, "AwayTeam": f.AwayTeam,
                "P_Home": round(adj["p_home"], 4), "P_Draw": round(adj["p_draw"], 4),
                "P_Away": round(adj["p_away"], 4), "Most_Likely_Score": adj["score"],
                "Top_3_Scores": "; ".join(f"{s} {v:.0%}" for s, v in adj["top_scores"]),
                "Home_Missing_Attack": round(hm, 3), "Away_Missing_Attack": round(am, 3),
                "Unadjusted_P_Home": round(base["p_home"], 4), "Unadjusted_P_Away": round(base["p_away"], 4),
                "Summary": describe(adj, f.HomeTeam, f.AwayTeam),
            })
            site_fixtures.append({
                "kickoff": f.Kickoff, "date": day.isoformat(), "home": f.HomeTeam, "away": f.AwayTeam,
                "hc": CODES[f.HomeTeam], "ac": CODES[f.AwayTeam],
                "base": compact(base), "adjusted": compact(adj),
                "home_missing": pct(hm), "away_missing": pct(am),
                "home_players": hp[:3], "away_players": ap[:3],
            })
        site_weeks.append({"gw": int(gw), "fixtures": site_fixtures})

    pd.DataFrame(csv_rows).to_csv("outlook_2026_2027.csv", index=False)
    write_json("outlook.json", {"weeks": site_weeks, "sensitivity": round(availability.sens, 3)})
    return site_weeks


def main():
    parser = argparse.ArgumentParser(description="Weekly Premier League prediction update")
    parser.add_argument("--no-understat", action="store_true",
                        help="Understat unavailable: use actual goals for past seasons")
    parser.add_argument("--weeks", type=int, default=6, help="gameweeks to look ahead")
    parser.add_argument("--sims", type=int, default=N_SIMS_DEFAULT, help="season simulations")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Could not infer format")
    now = pd.Timestamp.now(tz="UTC")

    print(f"1/5  Loading data (seasons {TRAIN_SEASON_CODES[0]}-{TRAIN_SEASON_CODES[-1]} + this season"
          f"{', WITHOUT Understat' if args.no_understat else ''})...")
    history, current, fixtures, season_teams = load_data(use_understat=not args.no_understat)
    print(f"     {len(history)} past matches, {len(current)} played this season "
          f"(latest {current['Date'].max():%d %b %Y})")
    overdue = int((pd.to_datetime(fixtures["Kickoff"], utc=True) < now - pd.Timedelta(days=2)).sum()) - len(current)
    if overdue > 0:
        print(f"     warning: {overdue} fixtures should have been played but have no result yet "
              f"(postponed, or the results file is lagging)")

    print("2/5  Fitting the model on everything played so far...")
    model, new_teams = fit_season_models(history, current, season_teams)

    print("3/5  Walk-forward track record (refitting before each gameweek)...")
    record = walk_forward(history, current, fixtures, season_teams)
    m = build_track_record(record, history)
    build_predictions(model, fixtures, current, record, new_teams)

    print(f"4/5  Simulating the rest of the season {args.sims} times...")
    table = simulate_season(model, fixtures, played=current, n_sims=args.sims)
    build_table(table, new_teams)

    print(f"5/5  Next {args.weeks} gameweeks with live injury and suspension news...")
    weeks = build_outlook(model, fixtures, current, args.weeks, now)

    write_json("meta.json", {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
        "understat_history": not args.no_understat,
        "matches_played": len(current),
        "latest_result": current["Date"].max().date().isoformat(),
        "next_gw": weeks[0]["gw"] if weeks else None,
        "rating_sd": RATING_SD,
    })

    print(f"\nTrack record so far ({int(m['n'])} matches): result right {m['result_hits']} "
          f"({m['result_acc']:.0%}), exact score {m['exact_hits']} ({m['exact_acc']:.0%}), "
          f"score in top 3 {m['top3_acc']:.0%}, log loss {m['log_loss']:.3f} "
          f"(naive {m['naive_log_loss']:.3f})")
    print("\nProjected final table:")
    print(table[["Projected_Rank", "Team", "Current_Points", "Expected_Points", "Points_Low",
                 "Points_High", "P_Title", "P_Top4", "P_Relegation"]].to_string(index=False))
    print("\nDone: CSVs and site/*.json updated.")


if __name__ == "__main__":
    main()
