"""Download football-data.co.uk CSVs and normalize them into one matches table.

Unified schema:
    date, league, season, home, away, home_goals, away_goals, result (H/D/A)
plus any betting-odds columns present. Odds are kept ONLY for benchmarking,
not as model features.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/{league}.csv"

LEAGUES = {
    "premier_league": "E0",
    "la_liga": "SP1",
    "serie_a": "I1",
    "bundesliga": "D1",
    "ligue_1": "F1",
}

ODDS_COLS = [
    "B365H", "B365D", "B365A",   # Bet365 (opening)
    "PSH", "PSD", "PSA",         # Pinnacle (opening)
    "PSCH", "PSCD", "PSCA",      # Pinnacle (closing)
    "AvgCH", "AvgCD", "AvgCA",   # market average (closing)
]

CORE_RENAME = {
    "Date": "date",
    "HomeTeam": "home",
    "AwayTeam": "away",
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result",
}


def season_code(start_year: int) -> str:
    """2005 -> '0506', 1999 -> '9900'."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    return f"{start_year}/{(start_year + 1) % 100:02d}"


def download_csv(league_key: str, start_year: int, raw_dir: Path, refresh: bool = False) -> Path | None:
    """Download one league-season CSV to raw_dir (cached). Returns None if unavailable."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{league_key}_{start_year}.csv"
    if path.exists() and not refresh:
        return path
    url = BASE_URL.format(code=season_code(start_year), league=LEAGUES[league_key])
    resp = requests.get(url, timeout=30)
    if resp.status_code != 200 or len(resp.content) < 200:
        return None
    path.write_bytes(resp.content)
    return path


def normalize(df: pd.DataFrame, league_key: str, start_year: int) -> pd.DataFrame:
    """Normalize one raw football-data frame into the unified schema."""
    df = df.rename(columns=CORE_RENAME)
    needed = ["date", "home", "away", "home_goals", "away_goals", "result"]
    df = df.dropna(subset=needed)
    # Football-data mixes dd/mm/yy and dd/mm/yyyy across seasons.
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed", errors="coerce")
    df = df.dropna(subset=["date"])
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)
    df["result"] = df["result"].str.strip()
    df["home"] = df["home"].str.strip()
    df["away"] = df["away"].str.strip()
    df["league"] = league_key
    df["season"] = start_year
    keep = ["date", "league", "season", "home", "away", "home_goals", "away_goals", "result"]
    keep += [c for c in ODDS_COLS if c in df.columns]
    out = df[keep].copy()
    for c in ODDS_COLS:
        if c not in out.columns:
            out[c] = pd.NA
    return out[["date", "league", "season", "home", "away", "home_goals", "away_goals", "result"] + ODDS_COLS]


def build_matches(
    start_year: int = 2005,
    end_year: int = 2026,
    leagues: list[str] | None = None,
    raw_dir: str | Path = "data/raw",
    refresh: bool = False,
) -> pd.DataFrame:
    """Download (or read cached) CSVs and return the unified matches table."""
    raw_dir = Path(raw_dir)
    leagues = leagues or list(LEAGUES)
    frames = []
    for league_key in leagues:
        for year in range(start_year, end_year + 1):
            path = download_csv(league_key, year, raw_dir, refresh=refresh)
            if path is None:
                print(f"  skip {league_key} {season_label(year)} (not available)")
                continue
            raw = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
            frames.append(normalize(raw, league_key, year))
            print(f"  ok   {league_key} {season_label(year)}: {len(frames[-1])} matches")
    if not frames:
        raise RuntimeError("No data downloaded. Check your network connection.")
    matches = pd.concat(frames, ignore_index=True)
    return matches.sort_values(["date", "league", "home"]).reset_index(drop=True)
