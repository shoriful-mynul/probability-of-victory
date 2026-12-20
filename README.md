# The Probability of Victory: How Predictive Are Online Chess Ratings?

**Author:** Shoriful Islam  
**Institution:** COMSATS University Islamabad  
**Course Context:** *Stanford Probability for AI* final project  
**Live Demo:** `[https://probability-of-victory.vercel.app/]`

---

## Research Question

> **How well does the difference between two players' online ratings predict the outcome of a rated chess game?**

---

## Project Overview

This empirical, reproducible research project evaluates how accurately and reliably the signed difference between two players' online Lichess ratings (`white_rating - black_rating`) predicts the three-way outcome of a rated chess game (`White win`, `Draw`, or `Black win`).

It includes:
- A deterministic, standard-library Python data audit, cleaning, and modeling pipeline.
- An immutable, SHA-256-verified primary baseline (`artifacts/baseline_v1/`).
- An isolated exploratory secondary model testing whether average player rating adds predictive information.
- Paired held-out bootstrap confidence intervals (`B = 2,000`, fixed seed `42`).
- A static academic research showcase with an interactive client-side **Probability Explorer** and a separate, standalone **Interactive Chessboard** (`chess.js` legal-move demo with no engine or connection to the models).
- Submission-ready deliverables under `final-submission/`.

---

## Methodology & Models

### Primary Model (Immutable Baseline — `artifacts/baseline_v1/`)
- **Specification:** Unregularized 3-class multinomial logistic regression (`Outcome ~ white_rating - black_rating`, reference class: `black`), fitted by damped Newton-Raphson MLE (`6` iterations, `max |gradient| = 5.81e-13`, fixed seed `42`).
- **Conservation of games:** `20,058` raw rows = `15,466` analyzed rated games + `4,592` excluded (`945` duplicate-ID rows, `3,646` unrated games, `1` rated self-play game `rZDhnp9r`).
- **Chronological 80/20 split:** Ordered by best-available `(created_at_ms, id)` without splitting tied timestamps: **`12,373`** training games (`80.00%`) / **`3,093`** held-out test games (`20.00%`).

### Secondary Exploratory Model (`pipeline/secondary_model.py`, separate from baseline)
- **Specification:** `Outcome ~ rating_difference + average_rating`, where `average_rating = (white_rating + black_rating) / 2`, using training-only z-score standardization on the exact frozen `baseline_v1` train/test game IDs (`0` missing features).
- Does **not** replace or alter the frozen primary baseline.

---

## Main Findings

### Held-Out Test Performance — Primary Model (`n = 3,093`)
- **Classification accuracy:** **61.24%** (`1,894 / 3,093` = `61.23505%` rounded half-up; stored 5-decimal JSON value `0.61235`; 95% CI `[0.59554, 0.63013]`) vs. **49.69%** majority-class baseline (`64.38%` on decisive games).
- **Multiclass log loss:** **0.78650 nats** (95% CI `[0.76527, 0.80637]`) vs. `0.85376` null; mean negative log₁₀ likelihood `0.34157`; test McFadden pseudo-R² `0.07878`.
- **Brier scores:** Multiclass `0.48473` (`[0.47277, 0.49564]`); White expected-score `0.20759` (`[0.20262, 0.21220]`).
- **Expected White-score calibration:** Decile ECE **0.02480** (`2.48%`), decile MACE `0.02482` (`0.02481` from unrounded predictions CSV), overall mean bias `+0.00438`.
- **Three-class limitation:** Argmax predicts **0 draws** out of `3,093` test games (`p_draw` peaks at `0.04776`). **Macro F1 = 0.41595** (`[0.40476, 0.42756]`), **Weighted F1 = 0.59495** (`[0.57808, 0.61332]`), **Balanced Accuracy = 0.42691** (`[0.41571, 0.43855]`). Draw precision is undefined (`0/0`) in all `2,000/2,000` bootstrap replicates.

### Secondary Exploratory Model & Paired Bootstrap (`B = 2,000`, seed `42`)
- **In-sample fit:** Average rating shows a statistically detectable draw-vs-Black association (`+0.06777` per `+100` avg rating points, `p = 5.26e-05`; nested LR `χ² = 19.34`, `df = 2`, `p = 6.33e-05`).
- **Out-of-sample result:** Still predicts **0 draws**, and **all 7 paired 95% bootstrap CIs (`Secondary − Primary`) include zero** (e.g., log loss `−0.00039 [−0.00203, +0.00109]`, accuracy `−0.00291 [−0.00647, +0.00065]`). No reliable evidence of out-of-sample improvement over the simpler primary baseline.

---

## Research Limitations

1. **Selected-user sampling & era:** Scraped from selected Lichess users (August 17, 2013 – September 4, 2017; `68.4%` in 2017). **Not** representative of all Lichess players and does **not** cover 2025–2026 data.
2. **Rating pool definition:** Ratings are Lichess **Glicko-2** ratings—**not** FIDE over-the-board Elo. The CSV omits explicit `variant`, `speed`, and Glicko-2 RD/volatility/provisional fields.
3. **Repeated players across splits:** `588` players appear in both train and test (`65.79%` of test games include ≥1 training player; `8.92%` include both), making independence-based standard errors optimistic.
4. **Excel timestamp rounding:** Lines `2–9,288` contain 6-significant-digit scientific-notation timestamps. All `516` conflicting duplicate IDs recovered exact copies (`0` analytical conflicts), leaving `7,068` unique analyzed rated games (`45.70%`) unrecoverably rounded (`10` boundary-ambiguous test games within `±1.389 h`; worst-case shift `20` lower-bound / `0` upper-bound).
5. **Conditional bootstrap intervals:** Reflect fixed test-set resampling variability only—not model-fitting, selection, overlap, or timestamp uncertainty.
6. **Expected-score vs. multiclass calibration:** Expected-score ECE evaluates only `P(W) + 0.5 × P(D)` and is distinct from per-class one-vs-rest calibration (`White: 0.02107`, `Draw: 0.00748`, `Black: 0.03100` in `baseline_v1`).

---

## Technology Stack

- **Data pipeline & statistics:** Python `>= 3.10` (**standard library only** — no `pip` packages required; fixed seed `42`).
- **Frontend showcase:** React 19, TypeScript, Vite 8, Tailwind CSS v4, Lucide React.
- **Interactive chessboard (standalone demo):** `chess.js` (`^1.4.0`) with custom vector SVG pieces (no engine, no model link).
- **Build safety:** `publicDir: false` in `vite.config.ts` prevents the raw CSV in `public/` from being copied into `dist/`.

---

## Local Setup & Reproduction

### 1. Run the Website Locally
```bash
npm install
npm run lint     # tsc --noEmit
npm run build    # outputs clean static site to dist/ (no raw CSV)
npm run preview  # preview production build locally
```

### 2. Reproduce the Python Research Pipeline
Download `games.csv` from Kaggle (below), place it at `public/assets/aistudio/games_e7aadff1.csv` (gitignored), and run:

```bash
python3 pipeline/data_audit.py --input public/assets/aistudio/games_e7aadff1.csv --output pipeline/output/audit.json
python3 pipeline/analyze.py --input public/assets/aistudio/games_e7aadff1.csv --output-dir pipeline/output --web-data-dir src/data
python3 pipeline/secondary_model.py
python3 pipeline/uncertainty_analysis.py
```

See `docs/REPRODUCIBILITY.md` for expected SHA-256 hashes and verification steps.

---

## Dataset Attribution

- **Title:** *Chess Game Dataset (Lichess)*
- **Creator:** datasnaek (Mitchell J)
- **Source:** https://www.kaggle.com/datasets/datasnaek/chess
- **License:** CC0: Public Domain (accessed `2026-12-19`)
- **Raw CSV SHA-256:** `e7aadff104a610afb5403caf81c1461babecb0dc87760ff5eea7dc0e7a4a8129` (`7,672,655` bytes; gitignored and excluded from `dist/` and `final-submission/`).

---

## Repository Structure

- `artifacts/baseline_v1/` — Frozen primary experiment snapshot (`manifest.json` SHA-256 verified)
- `artifacts/secondary_model/` — Isolated exploratory secondary model outputs
- `pipeline/` — Stdlib-only Python audit, primary, secondary, and bootstrap scripts
- `src/` — React showcase, interactive Probability Explorer, standalone Chessboard, and static read-only JSON bundles (`analysis.json`, `exploratory.json`)
- `writeup/` — Full Markdown research report and 2-page brief
- `final-submission/` — Submission-ready PDFs, summaries, provenance docs, and 16:9 thumbnail (`PROJECT-THUMBNAIL.jpg`)
- `docs/REPRODUCIBILITY.md`, `SOURCES.md`, `AI-NOTES.md` — Reproducibility, provenance, and AI disclosure
