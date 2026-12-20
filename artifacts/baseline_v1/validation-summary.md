# Baseline v1 Validation Summary (Frozen)

**Baseline ID:** `baseline_v1`  
**Status:** Immutable validated reference — do not overwrite, retrain, or modify. Secondary experiments must write to separate files and output directories.

## Verified Primary Metrics (Held-Out Test Set, n = 3,093)

- **Raw CSV rows:** 20,058 (16 columns, 0 missing cells)
- **Analyzed rated games:** 15,466
- **Exclusions (exact conservation `20,058 = 15,466 + 4,592`):**
  - Duplicate game-ID rows: 945 (516 formatting-only conflicts; 0 analytical conflicts; 516/516 exact copies recovered)
  - Unrated games: 3,646
  - Self-play rated game (`rZDhnp9r`): 1
  - Invalid rated flags / timestamps / ratings / outcomes: 0
- **Split:** 12,373 train (`80.00%`, `2013-08-17T20:37:48Z` to `2017-08-25T16:11:37Z`) / 3,093 test (`20.00%`, `2017-08-25T16:18:02Z` to `2017-09-04T02:45:43Z`)
- **Convergence:** 6 Newton-Raphson iterations, `max |gradient| = 5.81e-13`
- **Accuracy:** `0.61235` (1,894 / 3,093; majority-class White baseline: `0.49693`; decisive accuracy: `0.64378`)
- **Multiclass log loss:** `0.78650` nats (null: `0.85376`; mean neg. log₁₀ likelihood: `0.34157`; test McFadden pseudo-R²: `0.07878`)
- **Multiclass Brier score:** `0.48473` (OVR sum: White `0.22061` + Draw `0.04637` + Black `0.21775`)
- **White expected-score Brier score:** `0.20759`
- **Expected White-score calibration:** decile ECE `0.02480`, decile MACE `0.02482` (`0.02481` from unrounded CSV), fixed 0.10-width ECE `0.02315`, MACE `0.03116`, mean predicted `0.51696` vs. actual `0.52134` (bias `+0.00438`)
- **Per-class OVR decile ECE:** White `0.02107`, Draw `0.00748`, Black `0.03100`
- **Confusion matrix (actual rows `[W, D, B]` × predicted cols `[W, D, B]`):** `[[1101, 0, 436], [94, 0, 57], [612, 0, 793]]`
- **Draw predictions:** `0` of `3,093`
- **Per-class metrics:**
  - White win (support 1,537): Precision `0.6093`, Recall `0.7163`, F1 `0.6585`
  - Draw (support 151): Precision `0.0000`, Recall `0.0000`, F1 `0.0000`
  - Black win (support 1,405): Precision `0.6166`, Recall `0.5644`, F1 `0.5894`
- **Macro F1:** `0.4160` · **Weighted F1:** `0.5949` · **Balanced Accuracy:** `0.4269`

## Timestamp, Overlap & Provenance Limitations Preserved

- **CSV block structure:** Lines `2–9,288` (`9,287` rows) contain Excel 6-significant-digit scientific-notation timestamps and uppercase booleans; lines `9,289–20,059` (`10,771` rows) preserve exact millisecond timestamps and title-case booleans.
- **Unrecoverable rounded timestamps:** 7,068 unique analyzed rated games (`45.70%`: 6,142 train [49.64%], 926 test [29.94%]). Max rounding error verified against the 516 recoverable duplicates: `4,983,775 ms` (`1.384 h`).
- **Split-boundary uncertainty (`±5,000,000 ms / ±1.389 h`):** 10 test games (`0.32%` of test) at `1503680000000` (`2017-08-25T16:53:20Z`) straddle the cutoff. Worst-case lower-bound shift moves 20 games; upper-bound shift moves 0 games. Naive first-row dedup would have shifted 2 games.
- **Player overlap:** 588 overlapping players; 2,035 / 3,093 (65.79%) test games involve ≥1 player seen in train; 276 / 3,093 (8.92%) involve both players seen in train.
- **Dataset scope & caveats:** Selected-user convenience sample from August 2013 – September 2017 (68.4% in 2017; not 2025–2026); Lichess ratings (not FIDE Elo); CC0: Public Domain on Kaggle; omits explicit `variant`, `speed`, Glicko-2 RD/volatility/provisional flags, and original scraper code.
