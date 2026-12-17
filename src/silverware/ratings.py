"""Elo ratings for football matches.

v1 runs Elo *within* each league. Ratings are not comparable across leagues
until we add European-competition results as a bridge (planned for the UCL stage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULTS = dict(
    k=20.0,                 # base update size
    home_adv=65.0,          # Elo points added to the home side
    initial=1500.0,         # rating for teams on first sight
    promoted=1430.0,        # rating for a team newly arriving in a league mid-history
    season_regression=0.25, # fraction pulled back toward league mean each new season
)


def expected_home_score(elo_home: float, elo_away: float, home_adv: float) -> float:
    """Expected score (win=1, draw=0.5, loss=0) for the home side."""
    return 1.0 / (1.0 + 10.0 ** (-(elo_home + home_adv - elo_away) / 400.0))


def goal_diff_multiplier(goal_diff: int, rating_gap: float) -> float:
    """World-football-Elo style margin multiplier, damped for already-lopsided gaps."""
    gd = abs(goal_diff)
    if gd <= 1:
        base = 1.0
    elif gd == 2:
        base = 1.5
    else:
        base = (11.0 + gd) / 8.0
    return base * (2.2 / (0.001 * abs(rating_gap) + 2.2))


def compute_elo(matches: pd.DataFrame, **overrides) -> pd.DataFrame:
    """Add pre-match Elo columns: elo_home, elo_away, elo_diff, elo_exp_home.

    Uses only information available before each match (no leakage). Matches
    must contain: date, league, season, home, away, home_goals, away_goals.
    """
    p = {**DEFAULTS, **overrides}
    df = matches.sort_values(["date", "league", "home"]).reset_index(drop=True).copy()

    ratings: dict[tuple[str, str], float] = {}   # (league, team) -> elo
    seen_leagues: set[str] = set()
    last_season: dict[str, int] = {}
    first_season: dict[str, int] = {}

    elo_home = np.empty(len(df))
    elo_away = np.empty(len(df))

    for i, row in enumerate(df.itertuples(index=False)):
        league, season = row.league, row.season

        # New season in this league: regress all its teams toward the league mean.
        if last_season.get(league) != season:
            if league in seen_leagues:
                members = [k for k in ratings if k[0] == league]
                if members:
                    mean = np.mean([ratings[k] for k in members])
                    for k in members:
                        ratings[k] = ratings[k] + p["season_regression"] * (mean - ratings[k])
            last_season[league] = season
            first_season.setdefault(league, season)

        def get(team: str) -> float:
            key = (league, team)
            if key not in ratings:
                # Everyone in a league's first season starts at `initial`;
                # teams arriving later are treated as promoted sides.
                ratings[key] = p["initial"] if season == first_season[league] else p["promoted"]
            return ratings[key]

        h, a = get(row.home), get(row.away)
        elo_home[i], elo_away[i] = h, a

        exp_h = expected_home_score(h, a, p["home_adv"])
        gd = row.home_goals - row.away_goals
        actual_h = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)
        mult = goal_diff_multiplier(gd, h + p["home_adv"] - a)
        delta = p["k"] * mult * (actual_h - exp_h)
        ratings[(league, row.home)] = h + delta
        ratings[(league, row.away)] = a - delta
        seen_leagues.add(league)

    df["elo_home"] = elo_home
    df["elo_away"] = elo_away
    df["elo_diff"] = df["elo_home"] - df["elo_away"] + p["home_adv"]
    df["elo_exp_home"] = 1.0 / (1.0 + 10.0 ** (-df["elo_diff"] / 400.0))
    return df
