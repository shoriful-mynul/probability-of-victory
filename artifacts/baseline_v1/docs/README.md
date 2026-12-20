# The Probability of Victory: How Predictive Are Online Chess Ratings?

An empirical, reproducible research project investigating how well the signed difference between two players' online Lichess ratings (`white_rating - black_rating`) predicts the three-way outcome of a rated chess game (`white`, `draw`, `black`).

## Dataset

- **Source:** Kaggle, *Chess Game Dataset (Lichess)* by datasnaek (Mitchell J)
- **URL:** https://www.kaggle.com/datasets/datasnaek/chess
- **License:** CC0: Public Domain
- **Access Date:** 2026-12-19
- **Raw File SHA-256:** `e7aadff104a610afb5403caf81c1461babecb0dc87760ff5eea7dc0e7a4a8129` (see `pipeline/output/audit.json`)
- **Sampling Disclosure:** Collected from selected Lichess users, **not** randomly sampled from the entire Lichess population. Findings do not generalize to all Lichess games.

Raw CSV files are gitignored and must not be committed.

## Key Verified Results

- **Raw CSV rows:** 20,058 (16 columns, 0 missing cells)
- **Deduplicated rated analyzed games:** 15,466 (exclusions: 945 duplicate game-ID rows, 3,646 unrated games, 1 rated self-play game `rZDhnp9r`)
- **Chronological 80/20 split:** 12,373 training games (2013-08-17 to 2017-08-25) / 3,093 held-out test games (2017-08-25 to 2017-09-04)
- **Test accuracy:** 61.23% (vs 49.69% majority-class baseline; decisive-game accuracy 64.38%)
- **Multiclass log loss:** 0.78650 nats (vs 0.85376 null; mean negative log₁₀ likelihood 0.34157)
- **Expected White-score calibration:** decile ECE = 0.02480 (2.48%), decile MACE = 0.02482, overall mean bias = +0.00438

## Project Structure

- `pipeline/` — Self-contained Python 3.10+ audit and multinomial logistic regression pipeline (`data_audit.py`, `analyze.py`, `requirements.txt`, `README.md`)
- `pipeline/output/` — Generated audit JSON, metrics CSV, predictions CSV, full results JSON, and gitignored `cleaned_games.csv`
- `src/data/analysis.json` — Compact verified JSON artifact read statically by the React website
- `src/` — Responsive academic research website (React 19, Vite, Tailwind CSS v4, custom accessible SVG visualizations)
- `writeup/RESEARCH-REPORT.md` — Full academic report with actual verified findings
- `writeup/WRITEUP-TEMPLATE.md` — Reusable blank writeup template
- `SOURCES.md`, `AI-NOTES.md`, `docs/implementation-roadmap.md` — Provenance, AI disclosure, and rebuild roadmap

## Reproducing the Analysis and Website

```bash
# 1. Run raw dataset audit
python3 pipeline/data_audit.py --input public/assets/aistudio/games_e7aadff1.csv --output pipeline/output/audit.json

# 2. Run full pipeline (audit, cleaning, split, MLE model, calibration, export web JSON)
python3 pipeline/analyze.py --input public/assets/aistudio/games_e7aadff1.csv --output-dir pipeline/output --web-data-dir src/data

# 3. Type-check and build the static React research website
npm run lint
npm run build
```
