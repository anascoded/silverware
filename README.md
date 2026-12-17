# Silverware

Predict the winners of Europe's top five leagues and the Champions League.

Approach: match-level model (H/D/A probabilities) -> Monte Carlo season simulation.
Betting odds are used **only as a benchmark**, never as model features.

## Quickstart (run locally; needs internet)

    pip install -e .
    python -m silverware.cli build            # download 5 leagues 2005/06-2026/27, compute Elo
    python -m silverware.cli baseline         # Elo baseline vs closing odds, rolling by season
    pytest

## Roadmap
1. [x] Ingest + Elo baseline + backtest harness
2. [ ] Features (form, rest days, xG) + LightGBM multiclass + calibration
3. [ ] Season simulator -> title probabilities
4. [ ] Global Elo bridge across leagues + UCL simulation
