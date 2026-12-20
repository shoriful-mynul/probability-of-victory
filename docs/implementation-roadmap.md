# Implementation Roadmap

**Project:** *The Probability of Victory: How Predictive Are Online Chess Ratings?*  
**Status:** Emergency rebuild complete on uploaded Kaggle Lichess dataset (`public/assets/aistudio/games_e7aadff1.csv`).

---

## Pivot Summary

The earlier Part 1 roadmap targeted a 12-month Lichess `.pgn.zst` archive (`2025-11` to `2026-10`). Because of the immediate submission deadline, the project pivoted to the uploaded Kaggle *Chess Game Dataset (Lichess)* by datasnaek (`CC0`, 20,058 raw rows, August 2013 – September 2017). The prior plan is noted in `AI-NOTES.md` as superseded history.

## Completed Execution Order

- [x] **A. Inspect uploaded dataset and workspace** — Verified schema, 0 missing cells, duplicate-ID formatting forensics (516 formatting-only conflicts, 0 analytical conflicts), Excel-rounded scientific-notation timestamps (46.3% of raw rows), player overlap, and time-control bands.
- [x] **B. Build and run Python data audit** — `pipeline/data_audit.py` → `pipeline/output/audit.json`.
- [x] **C. Build and run analysis pipeline** — `pipeline/analyze.py` (stdlib Python 3.10+, exact damped Newton-Raphson MLE, seed `42`, chronological atomic 80/20 split, sensitivity checks) → `pipeline/output/results.json`, `cleaned_games.csv`, `test_predictions.csv`, `test_metrics.csv`, and `src/data/analysis.json`.
- [x] **D. Verify generated outputs and metrics** — Exact conservation check (`20,058 = 15,466 + 4,592`), full MLE convergence (`max |g| = 5.81e-13`, 6 iterations).
- [x] **E. Build React research website** — All 11 sections with custom accessible SVG charts, interactive probability explorer, calibration toggle, confusion matrix toggle, client-side JSON/CSV downloads, and honest "Analysis pending" fallback.
- [x] **F. Write research report and supporting docs** — `README.md`, `SOURCES.md`, `AI-NOTES.md`, `writeup/RESEARCH-REPORT.md`, `writeup/WRITEUP-TEMPLATE.md`, `docs/implementation-roadmap.md`.
- [x] **G–H. Final TypeScript, lint, and Vite production build verification.**

## Remaining Submission Checklist (Author Actions)

- Review `writeup/RESEARCH-REPORT.md` and adjust tone/author name/course metadata before final submission.
- Export `writeup/RESEARCH-REPORT.md` to PDF if your course portal requires a PDF upload.
- Confirm you do not commit raw CSVs (`data/`, `public/assets/aistudio/*.csv`, `pipeline/output/cleaned_games.csv`) when pushing to GitHub.
- Verify the final site visually in your browser (note: ignore third-party browser extension `fetch` getter errors unrelated to the app).
