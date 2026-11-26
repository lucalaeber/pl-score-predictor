"""
Injury / suspension adjustment, from FPL player news (see fpl.py).

For every flagged player this works out the chance he misses each upcoming
fixture, using the wording of the FPL news:

  "Expected back 20 Dec" / "Suspended until 5 Dec"  out for fixtures before
                                                    that date, available after
  "75% chance of playing"                           doubtful for the next
                                                    gameweek only
  "Unknown return date"                             out next gameweek, then
                                                    UNKNOWN_PERSISTENCE per
                                                    further gameweek

A team's "missing share" is the share of its season xG + xA belonging to the
players expected to be missing. Its expected goals are scaled down for it.

What is and isn't modelled -- worth knowing before trusting the numbers:
  * Attack only. There's no equally good free signal for defensive
    importance, so missing defenders and goalkeepers are NOT adjusted for.
  * Both the effect size (REPLACEMENT_SHARE) and UNKNOWN_PERSISTENCE are
    assumptions. injury_effect.py checks the first against this season (a small
    sample: it can confirm it's plausible, not pin it down). FPL keeps no
    historical injury news, so none of this can be backtested over past
    seasons the way the rest of the model is.
  * Players who have left their club aren't treated as injuries.
  * A player already out for several weeks is slightly double-counted, since
    the ratings include this season's matches without him.
  * News is a snapshot from the moment it's fetched, and gets less reliable
    the further ahead the fixture is.
"""

import collections
import datetime as dt
import re

from fpl import team_names

REPLACEMENT_SHARE = 0.5    # assumption: substitute supplies half of a missing player's output
UNKNOWN_PERSISTENCE = 0.8  # assumption: chance an open-ended absence continues each further GW
MAX_MISSING_SHARE = 0.5    # cap on a team's missing share
MIN_GOAL_SCALE = 0.5       # a team's expected goals are never scaled below half
MIN_SHARE = 0.02           # ignore players below 2% of team xG+xA

_DATE = re.compile(r"(?:Expected back|Suspended until) (\d{1,2} [A-Z][a-z]{2})")
_LEFT = re.compile(r"\b(has joined|joined|has returned to|has departed|departed|left the club|loan)\b", re.I)


def return_date(news: str, season_start_year: int = 2026):
    """The expected-back / end-of-ban date in a news line, if it has one."""
    found = _DATE.search(news or "")
    if not found:
        return None
    day = dt.datetime.strptime(f"{found.group(1)} 2000", "%d %b %Y")
    year = season_start_year if day.month >= 7 else season_start_year + 1
    return dt.date(year, day.month, day.day)


def has_left(player) -> bool:
    return player["status"] == "u" and bool(_LEFT.search(player["news"] or ""))


def p_out(player, weeks_ahead: int, match_date: dt.date, use_this_round: bool = False) -> float:
    """Probability the player misses a fixture `weeks_ahead` gameweeks after
    the next one (0 = the next gameweek)."""
    status, news = player["status"], player["news"] or ""
    chance = player["chance_of_playing_this_round" if use_this_round else "chance_of_playing_next_round"]
    if status == "a" and (chance is None or chance == 100):
        return 0.0

    back = return_date(news)
    if back is not None:
        return 1.0 if match_date < back else 0.0
    if chance is not None and chance > 0:        # a doubt, resolved within a week
        return 1 - chance / 100 if weeks_ahead == 0 else 0.0
    if status == "n":                            # left out of one squad
        return 1.0 if weeks_ahead == 0 else 0.0
    return UNKNOWN_PERSISTENCE ** weeks_ahead    # open-ended absence


def involvement_factor(bootstrap) -> float:
    """League-wide xG+xA divided by xG. A chance is counted once for the
    shooter (xG) and once for the creator (xA), so a player's share of team
    xG+xA overstates the share of the team's chances he's involved in by
    roughly this factor; it's measured from the data, not assumed."""
    xg = sum(float(p["expected_goals"]) for p in bootstrap["elements"])
    xgi = sum(float(p["expected_goal_involvements"]) for p in bootstrap["elements"])
    return xgi / xg


def sensitivity(bootstrap) -> float:
    """Fraction of a team's xG lost per unit of missing xG+xA share."""
    return (1 - REPLACEMENT_SHARE) * involvement_factor(bootstrap)


def goal_scale(missing_share: float, sens: float) -> float:
    return max(MIN_GOAL_SCALE, 1 - sens * missing_share)


class Availability:
    """Per-team expected missing attack for any upcoming fixture."""

    def __init__(self, bootstrap):
        self.names = team_names(bootstrap)
        self.sens = sensitivity(bootstrap)
        total = collections.defaultdict(float)
        for p in bootstrap["elements"]:
            total[p["team"]] += float(p["expected_goal_involvements"])
        self.squads = collections.defaultdict(list)  # team name -> [(share, player)]
        for p in bootstrap["elements"]:
            if not total[p["team"]] or has_left(p):
                continue
            share = float(p["expected_goal_involvements"]) / total[p["team"]]
            if share >= MIN_SHARE:
                self.squads[self.names[p["team"]]].append((share, p))

    def missing(self, team: str, weeks_ahead: int, match_date: dt.date, use_this_round: bool = False):
        """(missing share, [absentees, biggest first])"""
        total, players = 0.0, []
        for share, p in self.squads[team]:
            prob = p_out(p, weeks_ahead, match_date, use_this_round)
            if prob <= 0:
                continue
            total += share * prob
            players.append({"name": p["web_name"], "share": round(share, 3), "p_out": round(prob, 2),
                            "news": p["news"]})
        players.sort(key=lambda x: -x["share"] * x["p_out"])
        return min(total, MAX_MISSING_SHARE), players
