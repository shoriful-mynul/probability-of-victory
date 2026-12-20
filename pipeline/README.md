# Analysis Pipeline

This folder contains the self-contained, reproducible Python audit and modeling pipeline for **The Probability of Victory: How Predictive Are Online Chess Ratings?**

## Requirements

- **Python 3.10+** (standard library only; zero third-party packages required to run).
- Raw CSV placed at `data/raw/games.csv` (or `public/assets/aistudio/games_e7aadff1.csv`), downloaded from Kaggle:
  https://www.kaggle.com/datasets/datasnaek/chess (CC0: Public Domain).

## Commands

Run from the repository root:

```bash
# 1. Run raw dataset audit only
python3 pipeline/data_audit.py --input public/assets/aistudio/games_e7aadff1.csv --output pipeline/output/audit.json

# 2. Run full audit, cleaning, chronological split, multinomial logistic regression,
#    calibration evaluation, robustness checks, and export web JSON bundle
python3 pipeline/analyze.py --input public/assets/aistudio/games_e7aadff1.csv --output-dir pipeline/output --web-data-dir src/data
```

If `--input` is omitted, the scripts search `data/raw/games.csv`, `public/assets/aistudio/games_e7aadff1.csv`, and `./games.csv`, failing with a helpful error if none is found.

## Outputs

- `pipeline/output/audit.json` — Raw schema, missingness, duplicate analysis, timestamps, player concentration, and time-control estimates.
- `pipeline/output/cleaned_games.csv` — Cleaned, deduplicated rated dataset *(gitignored)*.
- `pipeline/output/test_predictions.csv` — Row-level held-out test predictions.
- `pipeline/output/test_metrics.csv` — Flat summary table of held-out evaluation metrics.
- `pipeline/output/results.json` — Full verified results artifact.
- `src/data/analysis.json` — Compact verified JSON bundle consumed statically by the React research website.

## Methodological Details

- **Predictor:** Signed rating difference `rating_diff = white_rating - black_rating` (scaled by `1/400` during optimization for numerical conditioning; reported per 1, per 100, and per 400 rating points).
- **Target:** `white` (score 1.0), `draw` (score 0.5), `black` (score 0.0, reference class).
- **Estimator:** Unregularized multinomial logistic regression via exact damped Newton-Raphson MLE (Armijo line search, convergence threshold `max |gradient| < 1e-10`). Exact observed Fisher information matrix yields asymptotic standard errors, Wald z-statistics, 95% confidence intervals, and two-sided p-values.
- **Train/Test Split:** Chronological 80/20 split sorted by `(created_at_ms, id)` with atomic timestamp handling (identical timestamps are never split across train and test).
- **Expected White Score:** `P(white) + 0.5 * P(draw)`.
- **Random Seed:** Fixed at `42`.

## Raw Data Policy

Do **not** commit raw CSV files or `pipeline/output/cleaned_games.csv` to Git. Both are excluded in `.gitignore`.
