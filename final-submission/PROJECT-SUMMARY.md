# Project Summary: The Probability of Victory

**Title:** *The Probability of Victory: How Predictive Are Online Chess Ratings?*  
**Author:** Shoriful Islam  
**Institution:** COMSATS University Islamabad  
**Course Context:** Stanford Probability for AI final project  
**Submission Package Date:** December 19, 2026

---

## Research Question

> How well does the difference between two players' online ratings predict the outcome of a rated chess game?

---

## Dataset & Provenance

- **Source:** Kaggle, *Chess Game Dataset (Lichess)* by datasnaek (Mitchell J) — `https://www.kaggle.com/datasets/datasnaek/chess`
- **License:** CC0: Public Domain (accessed `2026-12-19`)
- **Raw file:** `20,058` rows × `16` columns, `0` missing cells (`7,672,655` bytes; SHA-256 `e7aadff104a610afb5403caf81c1461babecb0dc87760ff5eea7dc0e7a4a8129`). Excluded from this submission package.
- **Period:** August 17, 2013 – September 4, 2017 (`68.4%` in 2017; does **not** cover 2025–2026 data).
- **Sampling limitation:** Collected from selected Lichess users, **not** randomly sampled from the entire Lichess population. Ratings are Lichess Glicko-2 online ratings—**not** FIDE Elo.

---

## Methodology

1. **Deterministic cleaning (`20,058 = 15,466 + 4,592` exact):** Removed `945` duplicate-ID rows (`516` formatting-only Excel conflicts all recovered exact copies; `0` analytical conflicts), `3,646` unrated games, and `1` rated self-play game (`rZDhnp9r`).
2. **Chronological 80/20 split:** Ordered by `(created_at_ms, id)` without splitting tied timestamps: **`12,373`** training games (`80.00%`) / **`3,093`** held-out test games (`20.00%`).
3. **Frozen Primary Model (`artifacts/baseline_v1/`):** Unregularized 3-class multinomial logistic regression (`Outcome ~ white_rating − black_rating`, reference class Black win) fitted via damped Newton-Raphson MLE (`6` iterations, `max |g| = 5.81e-13`, seed `42`).
4. **Exploratory Secondary Model (separate from primary):** `Outcome ~ rating_difference + average_rating` using training-only z-score standardization on the exact frozen split IDs (`pipeline/secondary_model.py`).
5. **Statistical Uncertainty (Phase 2):** Paired test-set percentile bootstrap (`B = 2,000`, seed `42`, identical resampled game indices for primary and secondary, explicit zero-denominator tracking).
6. **Interactive Web Showcase:** React/Vite/Tailwind app presenting primary findings, exploratory comparison, bootstrap intervals, an independent client-side `ProbabilityExplorer`, and a standalone legal-move chessboard (`chess.js`, zero engine/eval/model connection).

---

## Key Verified Findings

### Primary Baseline (`baseline_v1`, immutable)
- **Accuracy:** **61.24%** (`1,894 / 3,093` = `61.23505%` rounded half-up; stored 5-decimal value **`0.61235`**) vs. `0.49693` majority-class baseline; decisive-game accuracy `0.64378` (`n = 2,942`).
- **Multiclass log loss:** **`0.78650`** nats (95% CI `[0.76527, 0.80637]`) vs. `0.85376` null; mean negative log₁₀ likelihood `0.34157`; test McFadden pseudo-R² `0.07878`.
- **Brier scores:** Multiclass `0.48473` (`[0.47277, 0.49564]`); White expected-score `0.20759` (`[0.20262, 0.21220]`).
- **Expected White-score calibration:** Decile ECE **`0.02480`** (`2.48%`), mean bias `+0.00438` (predicted `0.51696` vs. actual `0.52134`). Distinct from per-class OVR decile ECE (White `0.02107`, Draw `0.00748`, Black `0.03100` in `baseline_v1`).
- **Three-class limitation:** Argmax predicts **0 draws** out of `3,093` test games (`p_draw` peaks at `0.04776`). **Macro F1 = `0.41595`** (`[0.40476, 0.42756]`), **Weighted F1 = `0.59495`** (`[0.57808, 0.61332]`), **Balanced Accuracy = `0.42691`** (`[0.41571, 0.43855]`). Draw precision is undefined (`0/0`) in all `2,000/2,000` bootstrap replicates.

### Secondary Exploratory Model (`+ average_rating`)
- In-sample draw slope `+0.06777` per `+100` average rating points (`p = 5.26e-05`; nested LR `χ² = 19.34`, `df = 2`, `p = 6.33e-05`).
- Out-of-sample (`n = 3,093`): still predicts **0 draws**, and **all 7 paired 95% bootstrap CIs (`Secondary − Primary`) include zero** (e.g., log loss `−0.00039 [−0.00203, +0.00109]`, accuracy `−0.00291 [−0.00647, +0.00065]`). No reliable evidence of out-of-sample improvement over the frozen primary baseline.

---

## Key Limitations

1. **Selected-user convenience archive & era:** Not representative of all Lichess games, FIDE Elo, or modern 2025–2026 play.
2. **Repeated players:** `588` players appear in both train and test (`65.79%` of test games include ≥1 training player; `8.92%` include both), making independence-based standard errors optimistic.
3. **Excel timestamp rounding:** `7,068` unique analyzed rated games (`45.70%`) have unrecoverably rounded timestamps; `10` test games (`0.32%` of test) straddle the cutoff under `±1.389 h` bounds (`20` games shift lower-bound; `0` upper-bound).
4. **Missing metadata:** No explicit `variant`, `speed`, or Glicko-2 RD/volatility/provisional flags in the CSV.
5. **Conditional bootstrap intervals:** Reflect fixed test-set resampling variability only—not model-fitting, selection, overlap, or timestamp uncertainty.

---

## Contents of `final-submission/`

- `RESEARCH-REPORT.pdf` — Complete academic research report (generated from `writeup/RESEARCH-REPORT.md`).
- `RESEARCH-BRIEF.pdf` — Concise 2-page executive research brief (generated from `writeup/RESEARCH-BRIEF-2PAGE.md`).
- `PROJECT-SUMMARY.md` — This summary file.
- `REPRODUCIBILITY.md` — Step-by-step reproduction guide and verified SHA-256 hashes.
- `SOURCES.md` — Dataset, methodology references, and visual asset provenance.
- `AI-NOTES.md` — Transparent log of AI assistance across all phases.
- `PROJECT-THUMBNAIL.jpg` — Verified 16:9 conceptual editorial thumbnail (`1376 × 768`).
