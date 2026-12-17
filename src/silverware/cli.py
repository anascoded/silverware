"""Command line: python -m silverware.cli [build|baseline]"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .evaluate import elo_baseline_backtest
from .ingest import build_matches
from .ratings import compute_elo

PROCESSED = Path("data/processed/matches.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(prog="silverware")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="download data, compute Elo, save matches table")
    b.add_argument("--start", type=int, default=2005)
    b.add_argument("--end", type=int, default=2026)
    b.add_argument("--refresh", action="store_true")

    e = sub.add_parser("baseline", help="rolling-origin Elo baseline vs closing odds")
    e.add_argument("--first-test-season", type=int, default=2012)

    args = ap.parse_args()

    if args.cmd == "build":
        matches = build_matches(args.start, args.end, refresh=args.refresh)
        df = compute_elo(matches)
        PROCESSED.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(PROCESSED, index=False)
        print(f"Saved {len(df)} matches to {PROCESSED}")
    else:
        df = pd.read_parquet(PROCESSED)
        res = elo_baseline_backtest(df, args.first_test_season)
        print(res.round(4).to_string(index=False))
        print("\nMean:\n", res.drop(columns="season").mean().round(4).to_string())


if __name__ == "__main__":
    main()
