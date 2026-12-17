"""Metrics and a rolling-origin baseline evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

CLASSES = ["H", "D", "A"]  # ordered: home win, draw, away win


def log_loss_hda(y: pd.Series, probs: np.ndarray) -> float:
    idx = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    p = np.clip(probs[np.arange(len(idx)), idx], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def rps_hda(y: pd.Series, probs: np.ndarray) -> float:
    """Ranked probability score for ordered outcomes H > D > A (lower is better)."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()] = 1.0
    cum_diff = np.cumsum(probs, axis=1)[:, :-1] - np.cumsum(onehot, axis=1)[:, :-1]
    return float(np.mean(np.sum(cum_diff**2, axis=1) / (len(CLASSES) - 1)))


def odds_to_probs(df: pd.DataFrame, cols=("PSCH", "PSCD", "PSCA")) -> np.ndarray | None:
    """Normalized (margin-removed) implied probabilities from decimal odds."""
    if not all(c in df.columns for c in cols):
        return None
    odds = df[list(cols)].astype(float).to_numpy()
    inv = 1.0 / odds
    return inv / inv.sum(axis=1, keepdims=True)


def elo_baseline_backtest(df: pd.DataFrame, first_test_season: int) -> pd.DataFrame:
    """Rolling-origin test: for each season >= first_test_season, fit a multinomial
    logistic regression of H/D/A on elo_diff using all PRIOR seasons, score on that season.
    Also scores closing odds on the same rows as the benchmark.
    """
    rows = []
    for season in sorted(df["season"].unique()):
        if season < first_test_season:
            continue
        train = df[df["season"] < season]
        test = df[df["season"] == season]
        if train.empty or test.empty:
            continue
        model = LogisticRegression(max_iter=1000)
        model.fit(train[["elo_diff"]], train["result"])
        probs = model.predict_proba(test[["elo_diff"]])
        probs = probs[:, [list(model.classes_).index(c) for c in CLASSES]]
        rec = {
            "season": season,
            "n": len(test),
            "elo_logloss": log_loss_hda(test["result"], probs),
            "elo_rps": rps_hda(test["result"], probs),
        }
        bench = test.dropna(subset=["PSCH", "PSCD", "PSCA"]) if "PSCH" in test else test.iloc[0:0]
        if len(bench):
            bp = odds_to_probs(bench)
            rec["odds_logloss"] = log_loss_hda(bench["result"], bp)
            rec["odds_rps"] = rps_hda(bench["result"], bp)
        rows.append(rec)
    return pd.DataFrame(rows)
