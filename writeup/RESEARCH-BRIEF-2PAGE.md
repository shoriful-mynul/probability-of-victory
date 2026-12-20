# The Probability of Victory — Two-Page Executive Research Brief

**Author:** Shoriful Islam · **Institution:** COMSATS University Islamabad  
**Course Context:** Stanford Probability for AI final project  
**Date:** December 19, 2026  
**Full Report:** `writeup/RESEARCH-REPORT.md` (this brief summarizes, and does not replace, the full report)

---

## 1. Research Question & Dataset

**Question:** *How well does the difference between two players' online ratings predict the outcome of a rated chess game?*

We analyzed the Kaggle *Chess Game Dataset (Lichess)* by datasnaek (CC0: Public Domain; accessed `2026-12-19`; 20,058 raw rows × 16 columns, 0 missing cells). The archive spans **August 17, 2013 – September 4, 2017** (68.4% in 2017) and was scraped from **selected Lichess users**—not randomly sampled from the platform. Ratings are Lichess **Glicko-2** ratings, not FIDE Elo, and the CSV lacks explicit `variant`, `speed`, and Glicko-2 RD columns.

Deterministic cleaning conserved every row exactly (`20,058 = 15,466 + 4,592`), removing 945 duplicate-ID rows, 3,646 unrated games, and 1 rated self-play game (`rZDhnp9r`). An Excel rounding artifact affected lines `2–9,288`: all 516 conflicting duplicate IDs recovered exact millisecond timestamps (`0` analytical conflicts), leaving 7,068 unique analyzed rated games (`45.7%`) unrecoverably rounded. Under worst-case `±1.389 h` rounding bounds, 10 test games (`0.32%` of test) straddle the chronological split cutoff (`20` games shift lower-bound; `0` upper-bound).

---

## 2. Primary Model & Key Findings (`baseline_v1`, Frozen)

Using an atomic chronological 80/20 split (`12,373` train / `3,093` test), we fit an unregularized 3-class multinomial logistic regression (`Outcome ~ white_rating − black_rating`, reference class Black win) by exact damped Newton-Raphson MLE (`6` iterations, `max |g| = 5.81e-13`, seed `42`).

Per +100 rating points favoring White:
- **White vs. Black:** intercept `+0.0750` (`p = 0.00017`), slope `+0.4365` (`SE = 0.0115`, `p < 1e-100`, OR `1.55×`).
- **Draw vs. Black:** intercept `−2.2777` (`p < 1e-100`), slope `+0.1868` (`SE = 0.0234`, `p = 1.29e-15`, OR `1.21×`).

| Held-Out Test Metric (`n = 3,093`) | Primary Point | 95% Bootstrap CI (`B = 2,000`) | Reference / Note |
| --- | ---: | :---: | --- |
| Classification accuracy | **0.61235** | `[0.59554, 0.63013]` | Majority baseline: `0.49693` |
| Multiclass log loss (nats) | **0.78650** | `[0.76527, 0.80637]` | Null baseline: `0.85376` |
| Mean neg. log₁₀ likelihood | **0.34157** | — | Test McFadden R²: `0.07878` |
| Multiclass Brier score | **0.48473** | `[0.47277, 0.49564]` | Lower is better |
| White-score Brier score | **0.20759** | `[0.20262, 0.21220]` | Score ∈ `{0, 0.5, 1}` |
| Decile ECE (White score) | **0.02480** | — | Mean bias: `+0.00438` |
| Macro F1 | **0.41595** | `[0.40476, 0.42756]` | Draw F1 = `0.00000` |
| Balanced accuracy | **0.42691** | `[0.41571, 0.43855]` | Argmax predicts **0 draws** |

**Core nuance:** Rating difference produces reasonably calibrated expected White scores (`P(W) + 0.5 × P(D)` within `2.48%` decile ECE), yet **cannot serve as a reliable 3-class classifier**: because draws make up only `4.42%` of games (`4.88%` in test), maximum predicted draw probability peaks at `4.78%` and **zero draws** are predicted under argmax (Draw precision is undefined `0/0` in all 2,000 bootstrap replicates).

---

## 3. Secondary Exploratory Experiment & Uncertainty

Adding `average_rating = (white_rating + black_rating) / 2` on the exact frozen split IDs with training-only z-score standardization revealed a detectable **in-sample** draw association (`+0.06777` per +100 avg points, `p = 5.26e-05`; nested LR `χ² = 19.34`, `df = 2`, `p = 6.33e-05`). However, **out of sample** (`n = 3,093`), the secondary model still predicted **zero draws**, and **every paired 95% bootstrap CI (`Secondary − Primary`, `B = 2,000`, seed `42`) spanned zero**:
- Accuracy: `−0.00291 [−0.00647, +0.00065]`
- Multiclass log loss: `−0.00039 [−0.00203, +0.00109]`
- Multiclass Brier: `+0.00002 [−0.00033, +0.00034]`
- Macro F1: `−0.00177 [−0.00413, +0.00056]`

Thus, adding average rating provides no reliable evidence of improved held-out performance over the simpler primary baseline.

---

## 4. Major Limitations & Reproducibility

1. **Selected-user archive & period:** Results describe only this 2013–2017 non-random Kaggle sample, not all Lichess games or modern 2025–2026 play.
2. **Repeated players:** `588` players appear in both train and test (`65.8%` of test games involve ≥1 training player; `8.9%` involve both), making independence-based standard errors optimistic.
3. **Conditional bootstrap intervals:** Intervals capture fixed test-set resampling variability only—not model-fitting, selection, overlap, or timestamp uncertainty.
4. **Reproducibility:** Fully deterministic Python 3.10+ stdlib-only scripts (`data_audit.py`, `analyze.py`, `secondary_model.py`, `uncertainty_analysis.py`, seed `42`). See `docs/REPRODUCIBILITY.md` and `artifacts/baseline_v1/manifest.json`.
