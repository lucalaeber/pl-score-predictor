"""
Fantasy Premier League API client (free, public JSON, no login).

Used for the live official schedule (gameweeks and kickoff times, including
TV reschedules and postponements) and for player availability news.
"""

import pandas as pd
import requests

FPL = "https://fantasy.premierleague.com/api"
HEADERS = {"User-Agent": "Mozilla/5.0"}
TIMEOUT = (10, 30)

# FPL team name -> football-data.co.uk spelling used throughout the project
FPL_TEAM_MAP = {
    "Arsenal": "Arsenal", "Aston Villa": "Aston Villa", "Bournemouth": "Bournemouth",
    "Brentford": "Brentford", "Brighton": "Brighton", "Chelsea": "Chelsea",
    "Coventry City": "Coventry", "Crystal Palace": "Crystal Palace", "Everton": "Everton",
    "Fulham": "Fulham", "Hull City": "Hull", "Ipswich Town": "Ipswich", "Leeds": "Leeds",
    "Liverpool": "Liverpool", "Man City": "Man City", "Man Utd": "Man United",
    "Newcastle": "Newcastle", "Nott'm Forest": "Nott'm Forest", "Spurs": "Tottenham",
    "Sunderland": "Sunderland",
}


def get(path: str):
    resp = requests.get(f"{FPL}/{path}", headers=HEADERS, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def fetch_fpl():
    """(bootstrap, fixtures): teams/players/gameweeks, and all 380 fixtures."""
    return get("bootstrap-static/"), get("fixtures/")


def team_names(bootstrap) -> dict:
    names = {}
    for t in bootstrap["teams"]:
        if t["name"] not in FPL_TEAM_MAP:
            raise ValueError(f"Unmapped FPL team name: {t['name']!r}")
        names[t["id"]] = FPL_TEAM_MAP[t["name"]]
    return names


def schedule(bootstrap, fixtures) -> pd.DataFrame:
    """Gameweek, Date (UK calendar date), Kickoff (UTC ISO), HomeTeam,
    AwayTeam. Gameweek is 0 for a postponed match not yet rescheduled."""
    names = team_names(bootstrap)
    df = pd.DataFrame([{
        "Gameweek": f["event"] or 0,
        "Kickoff": f["kickoff_time"],
        "HomeTeam": names[f["team_h"]],
        "AwayTeam": names[f["team_a"]],
    } for f in fixtures])
    kickoff = pd.to_datetime(df["Kickoff"], utc=True)
    df["Date"] = pd.to_datetime(kickoff.dt.tz_convert("Europe/London").dt.date)
    return df.sort_values(["Gameweek", "Kickoff"]).reset_index(drop=True)
