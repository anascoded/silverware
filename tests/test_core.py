import numpy as np
import pandas as pd

from silverware.evaluate import elo_baseline_backtest, log_loss_hda, rps_hda
from silverware.ingest import normalize, season_code
from silverware.ratings import compute_elo


def synthetic_matches(n_seasons=6, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(8)]
    strength = {t: s for t, s in zip(teams, np.linspace(-1, 1, 8))}
    rows, day = [], pd.Timestamp("2010-08-01")
    for season in range(2010, 2010 + n_seasons):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                lam_h = np.exp(0.25 + 0.4 * (strength[h] - strength[a]))
                lam_a = np.exp(0.0 - 0.4 * (strength[h] - strength[a]))
                hg, ag = rng.poisson(lam_h), rng.poisson(lam_a)
                rows.append(dict(date=day, league="toy", season=season, home=h, away=a,
                                 home_goals=hg, away_goals=ag,
                                 result="H" if hg > ag else ("D" if hg == ag else "A")))
                day += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def test_season_code():
    assert season_code(2005) == "0506"
    assert season_code(1999) == "9900"


def test_normalize_mixed_dates():
    raw = pd.DataFrame({
        "Date": ["19/08/05", "20/08/2006"], "HomeTeam": ["A", "B"], "AwayTeam": ["C", "D"],
        "FTHG": [1, 2], "FTAG": [0, 2], "FTR": ["H", "D"],
    })
    out = normalize(raw, "premier_league", 2005)
    assert list(out["date"].dt.year) == [2005, 2006]
    assert out.loc[0, "result"] == "H"


def test_elo_ranks_strong_teams_higher_and_no_leakage():
    df = compute_elo(synthetic_matches())
    # first match of the first season: everyone starts equal
    assert df.loc[0, "elo_home"] == df.loc[0, "elo_away"] == 1500.0
    last = df[df.season == df.season.max()]
    final = pd.concat([last.groupby("home")["elo_home"].mean(), last.groupby("away")["elo_away"].mean()], axis=1).mean(axis=1)
    assert final["T7"] > final["T0"]


def test_baseline_beats_uniform():
    df = compute_elo(synthetic_matches(n_seasons=14))
    res = elo_baseline_backtest(df, first_test_season=2016)
    # single seasons of 56 matches are noisy; the average should clearly beat a uniform guess
    assert res["elo_logloss"].mean() < np.log(3)


def test_metrics_perfect_prediction():
    y = pd.Series(["H", "D", "A"])
    p = np.eye(3)
    assert log_loss_hda(y, p) < 1e-6
    assert rps_hda(y, p) == 0.0
