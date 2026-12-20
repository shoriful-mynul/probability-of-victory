# Reproducibility Guide

This guide documents how to reproduce every dataset audit, frozen primary baseline result, secondary exploratory experiment, bootstrap confidence interval, and static website build from scratch.

## 1. Environment Requirements

- **Python:** `>= 3.10` (verified on Python `3.11.2`). **Standard library only** — `pip`, `pandas`, `numpy`, and `scikit-learn` are **not** required.
- **Node.js & npm:** Required only to type-check, run, or build the React research showcase (`react 19`, `vite 8`, `tailwindcss 4`, `lucide-react`).
- **Fixed random seed:** `42` across all Python scripts.

## 2. Dataset Placement (Never Committed to Git)

1. Download **Chess Game Dataset (Lichess)** (`games.csv`) by datasnaek from:  
   `https://www.kaggle.com/datasets/datasnaek/chess` (CC0: Public Domain)
2. Place the raw CSV at:  
   `public/assets/aistudio/games_e7aadff1.csv`
3. Verify file integrity before running the pipeline:
   - Expected size: `7,672,655` bytes
   - Expected SHA-256: `e7aadff104a610afb5403caf81c1461babecb0dc87760ff5eea7dc0e7a4a8129`

```bash
sha256sum public/assets/aistudio/games_e7aadff1.csv
```

> **Privacy & Git policy:** `.gitignore` explicitly excludes `data/`, `public/assets/aistudio/*.csv`, and `pipeline/output/cleaned_games.csv`. Never commit raw or cleaned game-level CSVs, and never embed them in frontend bundles.

## 3. Exact Pipeline Commands & Expected Outputs

Run all commands from the repository root:

### Step A — Raw Dataset Audit
```bash
python3 pipeline/data_audit.py \
  --input public/assets/aistudio/games_e7aadff1.csv \
  --output pipeline/output/audit.json
```
- **Expected output:** `pipeline/output/audit.json` (`20,058` raw rows, `16` columns, `0` missing cells, `945` duplicate-ID rows, `516` formatting-only conflicts, `0` analytical conflicts).

### Step B — Frozen Primary Pipeline (`baseline_v1`)
```bash
python3 pipeline/analyze.py \
  --input public/assets/aistudio/games_e7aadff1.csv \
  --output-dir pipeline/output \
  --web-data-dir src/data
```
- **Expected outputs:**
  - `pipeline/output/cleaned_games.csv` (gitignored, SHA-256 `4dadc263041e3c02057423cf32afbdb947539532bfe47d90912b1273c05d1102`)
  - `pipeline/output/results.json` & byte-identical `src/data/analysis.json`
  - `pipeline/output/test_metrics.csv`
  - `pipeline/output/test_predictions.csv`
- **Core check:** `15,466` analyzed games (`12,373` train / `3,093` test), accuracy `0.61235`, log loss `0.78650`, decile ECE `0.02480`, `6` Newton-Raphson iterations (`max |g| = 5.81e-13`).

> Do **not** overwrite `artifacts/baseline_v1/`. That folder is the immutable reference snapshot verified by `artifacts/baseline_v1/manifest.json`.

### Step C — Secondary Exploratory Model (`+ average_rating`)
```bash
python3 pipeline/secondary_model.py
```
- **Expected outputs (in `pipeline/output/secondary_model/` and `artifacts/secondary_model/`):**
  - `config.json`, `results.json`, `results_deterministic.json`, `comparison.csv`, `test_metrics.csv`
  - `pipeline/output/secondary_model/test_predictions.csv`
- **Expected deterministic hashes:**
  - `results_deterministic.json`: `f61aaf85622388922e16cb506e8779ccdac2324b7f80d79f71aafb79109ce98b`
  - `test_predictions.csv`: `7440c186a8deb7c83693a749e05042c6b5fc431c66c99d38b68064ac44c6eca1`

### Step D — Phase 2 Bootstrap Uncertainty & Interpretation
```bash
python3 pipeline/uncertainty_analysis.py
```
- **Expected outputs (in `pipeline/output/uncertainty/`):**
  - `bootstrap_replicates_summary.json`
  - `confidence_intervals.json`
  - `paired_comparison.json`
  - `probability_curve.json`
  - `probability_table.csv`
  - `coefficient_interpretation.json`
- **Parameters:** `B = 2,000` paired resamples with replacement, fixed seed `42`, identical resampled indices for primary and secondary predictions.

### Step E — Static React Research Showcase
```bash
npm install
npm run lint
npm run build
```
- **Read-only web bundles:** `src/data/analysis.json` (immutable primary baseline) and `src/data/exploratory.json` (compact summary of secondary model + bootstrap CIs).
- **Thumbnail asset:** `src/assets/images/project_thumbnail_1797747272798.jpg` (`1376 × 768`, 16:9, copied into `dist/src/assets/images/` by `vite.config.ts`).

## 4. Baseline Integrity Verification

Confirm `artifacts/baseline_v1/` and `src/data/analysis.json` remain untouched:
- Compare `src/data/analysis.json` byte-for-byte against `artifacts/baseline_v1/outputs/results.json`.
- Verify every file SHA-256 listed in `artifacts/baseline_v1/manifest.json`.
