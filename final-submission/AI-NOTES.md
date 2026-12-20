# AI Notes

This log transparently distinguishes AI engineering/drafting assistance from the student author's project direction, decisions, and submission review.

## 2026-12-19 — Part 1: Repository Inspection and Architecture (Superseded)

- Documented an initial multi-month Lichess Rapid `.pgn.zst` streaming architecture in `docs/implementation-roadmap.md` before the emergency rebuild pivot.
- Note: That prior plan assumed a 12-month archive download (`2025-11` to `2026-10`) which is **not** what was executed here. Preserved as historical record.

## 2026-12-19 — Part 2: Emergency Project Rebuild (Kaggle Lichess Dataset)

### Human / Author Decisions & Ownership
- Selected the research topic, title (*The Probability of Victory: How Predictive Are Online Chess Ratings?*), and core research question.
- Approved the emergency rebuild pivot to the uploaded Kaggle *Chess Game Dataset (Lichess)* (`games.csv`, CC0) due to the submission deadline.
- Required strict scientific honesty: no fabricated metrics, full exclusion logging, non-random sampling disclosure, no FIDE Elo conflation, no unverified Rapid-only claim, and chronological splitting.
- Responsible for final verification, reading and understanding every equation/limitation, reviewing the report wording, and submitting the finished project.

### AI Assistance Performed
- **Dataset Inspection & Forensics:** Inspected the uploaded 20,058-row CSV (`public/assets/aistudio/games_e7aadff1.csv`), discovering 0 missing cells, 945 duplicate-ID rows (all 516 conflicts strictly formatting-only from Excel scientific-notation timestamp rounding and boolean casing), 1 rated self-play game (`rZDhnp9r`), absence of explicit `variant`/`speed`/RD columns, heavy 2017 temporal skew, and 65.8% player overlap between train and test.
- **Python Pipeline Implementation:** Wrote reproducible standard-library Python scripts (`pipeline/data_audit.py`, `pipeline/analyze.py`, `pipeline/requirements.txt`, `pipeline/README.md`) implementing deterministic deduplication, conservation-of-games accounting, atomic chronological 80/20 splitting, exact damped Newton-Raphson MLE for 3-class multinomial logistic regression, observed Fisher information standard errors/Wald tests/CIs, decile and fixed-width White-score calibration, confusion matrix, and four robustness checks.
- **Execution & Debugging:** Resolved a CSV `fieldnames` omission (`rated`) and adjusted Armijo line-search convergence tolerance for large summed log-likelihoods so Newton-Raphson converged to `max |gradient| = 5.81e-13` in 6 iterations.
- **React Website Build:** Rebuilt `src/App.tsx`, `src/index.css`, `src/types/analysis.ts`, `src/components/Charts.tsx`, `src/components/ConfusionMatrix.tsx`, and `src/components/ProbabilityExplorer.tsx` consuming `src/data/analysis.json` statically with zero external API calls and an honest "Analysis pending" fallback guard.
- **Documentation & Report Drafting:** Generated `README.md`, `SOURCES.md`, `writeup/RESEARCH-REPORT.md`, `writeup/WRITEUP-TEMPLATE.md`, and updated `docs/implementation-roadmap.md` using verified pipeline outputs only.
- **Browser Extension Error Note:** Investigated the user-reported `TypeError: Cannot set property fetch of #<Window> which has only a getter` stack trace (`chrome-extension://eppiocemhmnlbhjplcgkofciiegomcon/...`) and confirmed it originates from a third-party browser extension rather than the application code.

## 2026-12-19 — Phase 0: Baseline v1 Freeze

- **Action:** Froze the validated primary experiment under `artifacts/baseline_v1/` without moving, modifying, deleting, or retraining any original working files.
- **Preserved snapshot:** `model_config.json`, `validation-summary.md`, `manifest.json` (SHA-256 hashes + verified metrics + timestamp/provenance limitations), `pipeline/` (`data_audit.py`, `analyze.py`, `requirements.txt`, `README.md`), `outputs/` (`audit.json`, `results.json`, `test_metrics.csv`, `test_predictions.csv`), `web_data/analysis.json`, and `docs/` (`RESEARCH-REPORT.md`, `SOURCES.md`, `README.md`).
- **Excluded from archive/Git:** Raw CSV (`public/assets/aistudio/games_e7aadff1.csv`) and cleaned game-level dataset (`pipeline/output/cleaned_games.csv`) are referenced by SHA-256 hash only and not copied into `artifacts/baseline_v1/`.
- **Verification:** All copied baseline files match original working copies byte-for-byte; all 13 required primary baseline metrics and exclusion/timestamp findings verified unchanged. Ready for separate secondary experiments.

## 2026-12-19 — Phase 1: Secondary Exploratory Model (`average_rating`)

- **Action:** Added isolated script `pipeline/secondary_model.py` fitting `Outcome ~ rating_difference + average_rating` using training-only standardization on the exact frozen `baseline_v1` train/test IDs. Saved separate outputs under `pipeline/output/secondary_model/` and `artifacts/secondary_model/`, and appended clearly labelled exploratory Section 10 to `writeup/RESEARCH-REPORT.md`.
- **Untouched:** Primary pipeline outputs, `artifacts/baseline_v1/`, and the React website (`src/`, `src/data/analysis.json`) were not modified.
- **Reproducibility & integrity:** Ran twice with identical SHA-256 hashes for `results_deterministic.json` (`f61aaf8562238892...`) and `test_predictions.csv` (`7440c186a8deb7c8...`). All `baseline_v1` manifest hashes verified intact.

## 2026-12-19 — Phase 2: Statistical Uncertainty and Model Interpretation

- **Action:** Added isolated script `pipeline/uncertainty_analysis.py` running `B = 2,000` paired test-set percentile bootstrap resamples (seed `42`, identical indices for primary and secondary), zero-denominator tracking, illustrative probability tables (`−400` to `+400` + secondary at `1200/1500/1800/2100`), smooth primary curve across observed training range (`[−1290, +1056]`), and structured non-causal coefficient interpretation.
- **Outputs:** Saved separately under `pipeline/output/uncertainty/` (6 files; deterministic across two runs, aggregate hash `d3f131635908a32f...`). Primary `baseline_v1`, secondary outputs, and `src/` untouched.

## 2026-12-19 — Phase 3: Research Website Showcase & Final Documentation

- **Action:** Upgraded the existing React showcase (without rebuilding from scratch or modifying `artifacts/baseline_v1/` / `src/data/analysis.json`) to present author/institution metadata (Shoriful Islam, COMSATS University Islamabad, Stanford Probability for AI final project), a visual methodology pipeline, the 16:9 conceptual thumbnail (`src/assets/images/project_thumbnail_1797747272798.jpg`, `1376 × 768`), an upgraded client-side `ProbabilityExplorer` (White/Black rating inputs, validation, extrapolation warnings, optional secondary comparison), dedicated Secondary Exploratory Comparison and Statistical Uncertainty (paired bootstrap 95% CI forest plot + zero-denominator disclosure) sections, and expanded reproducibility commands.
- **New/Updated Artifacts:** `src/data/exploratory.json`, `src/types/exploratory.ts`, `src/components/ExploratoryAndUncertainty.tsx`, upgraded `src/components/ProbabilityExplorer.tsx` and `src/App.tsx`, Section 11 added to `writeup/RESEARCH-REPORT.md`, new `writeup/RESEARCH-BRIEF-2PAGE.md` and `docs/REPRODUCIBILITY.md`, and updated `README.md`, `SOURCES.md`, and `AI-NOTES.md`.
- **Untouched:** `artifacts/baseline_v1/*`, `pipeline/output/{audit.json,cleaned_games.csv,results.json,test_metrics.csv,test_predictions.csv}`, and `src/data/analysis.json` remain byte-identical.

