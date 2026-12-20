# The Probability of Victory: How Predictive Are Online Chess Ratings?

**Author:** Shoriful Islam  
**Institution:** COMSATS University Islamabad  
**Course Context:** Stanford Probability for AI final project  
**Date:** December 19, 2026  
**Dataset:** Kaggle, *Chess Game Dataset (Lichess)* by datasnaek (CC0: Public Domain)  
**Reproducibility:** `pipeline/data_audit.py`, `pipeline/analyze.py`, `pipeline/secondary_model.py`, `pipeline/uncertainty_analysis.py` (Python 3.10+ stdlib, fixed random seed = `42`)

---

## Abstract

This empirical study evaluates how well the signed difference between two players' online Lichess ratings (`white_rating - black_rating`) predicts the outcome of a rated chess game (`White win`, `Draw`, or `Black win`). Analyzing 15,466 deduplicated rated games from the publicly available Kaggle *Chess Game Dataset (Lichess)* (20,058 raw rows; August 2013 – September 2017; non-random user-sampled collection), we fit an unregularized multinomial logistic regression on the earliest 80% of games (n = 12,373) and evaluate predictions on a chronologically held-out 20% test set (n = 3,093) using atomic timestamp boundaries. On held-out games, the model achieves 61.24% classification accuracy (versus a 49.69% majority-class baseline), reduces multiclass log loss from 0.85376 to 0.78650 nats (mean negative log₁₀ likelihood = 0.34157; test McFadden pseudo-$R^2$ = 0.07878), and tracks actual White expected scores (`1`, `0.5`, `0`) with a decile weighted Expected Calibration Error (ECE) of 0.02480 (2.48%) and an overall mean bias of +0.00438. Because draws account for only 4.42% of analyzed games, argmax classification never predicts a draw—demonstrating why probabilistic scoring and calibration are essential complements to accuracy. Findings describe only the sampled users and 2013–2017 archive and must not be generalized to all Lichess games.

---

## 1. Introduction

Online chess platforms maintain continuous numerical ratings updated after every rated game to summarize relative playing strength. While players and commentators frequently translate rating gaps directly into win probabilities—often citing the classic Elo formula as a universal rule—empirical validation on real platform data is necessary to determine how predictive a rating difference actually is across all three outcomes (White win, Draw, Black win), how well expected scores calibrate out of sample, and what role color advantage and low draw rates play in shaping predictions.

Crucially, the ratings stored in this dataset come from **Lichess** (which uses the Glicko-2 rating system), **not** FIDE over-the-board Elo ratings. This project fits an empirical statistical model directly to observed Lichess outcomes rather than treating any theoretical rating formula as ground truth.

---

## 2. Research Question

> **How well does the difference between two players' online ratings predict the outcome of a rated chess game?**

We operationalize "how well" using four complementary perspectives on a chronologically held-out test set:
1. **Discrimination:** Classification accuracy (overall and decisive games only) compared against the majority-class baseline.
2. **Probabilistic scoring:** Multiclass log loss (nats), mean negative log₁₀ likelihood, test McFadden pseudo-$R^2$, multiclass Brier score, and White expected-score Brier score.
3. **Calibration:** Mean predicted expected White score (`P(White win) + 0.5 × P(Draw)`) compared against mean actual White score (`1`, `0.5`, `0`) in 10 equal-frequency (decile) bins and 10 fixed 0.10-width bins.
4. **Class-level behavior:** Confusion matrix and predicted class frequencies, highlighting the impact of low draw prevalence.

---

## 3. Dataset Description

### 3.1 Source and Sampling Limitation

- **Dataset:** *Chess Game Dataset (Lichess)*, collected by datasnaek (Mitchell J)
- **URL:** https://www.kaggle.com/datasets/datasnaek/chess
- **License:** CC0: Public Domain (verified on the Kaggle dataset listing; accessed 2026-12-19)
- **Raw dimensions:** 20,058 rows × 16 columns, 7,672,655 bytes, 0 missing cells.
- **Verified period & timestamp meaning:** `created_at` stores game creation time in Unix epoch milliseconds, spanning **`2013-08-17T20:33:53Z` to `2017-09-04T02:45:43Z`** across raw rows (`2013-08-17T20:37:48Z` to `2017-09-04T02:45:43Z` for analyzed rated games; 10,584 of 15,466 games [68.4%] occur in 2017). **This study does not cover 2025–2026 data.**
- **Rating provenance check:** Consecutive exact-timestamp rated games for active players (e.g., `taranga`: 1280 win → 1297 loss → 1289; 1317 loss → 1305 loss → 1292) and a sharp spike at rating `1500` (785 White, 763 Black vs. 22 at `1499`) are consistent with pre-game Lichess Glicko-2 rating snapshots. However, the CSV omits Glicko-2 `RD`, volatility, provisional indicators, and original scraper source code, so exact API extraction mechanics and pool mappings cannot be independently verified from the file alone.

This archive was scraped from **selected Lichess users**, not randomly sampled from the entire Lichess population. It is **not** a representative sample of all Lichess games, rating tiers, or modern play.

### 3.2 Forensic Data Audit: Physical CSV Structure & 516 Timestamp Conflicts

- **Physical spreadsheet artifact:** The raw CSV splits cleanly into two contiguous blocks:
  - **Lines `2–9,288` (`9,287` rows):** Every row has `created_at` and `last_move_at` rounded to 6 significant digits in scientific notation (e.g., `1.50412E+12`) and uppercase booleans (`TRUE`/`FALSE`), characteristic of re-saving through Excel.
  - **Lines `9,289–20,059` (`10,771` rows):** Every row preserves exact millisecond timestamps and title-case booleans (`True`/`False`).
- **516 conflicting duplicate IDs:** All 516 duplicate IDs with field differences occur *exclusively* in `('rated', 'created_at', 'last_move_at')`, and **516 / 516** have an exact full-precision copy recoverable in lines `9,289–20,059`. Verified mathematically: `float(f"{exact:.5e}") == sci` holds for 100% of pairs (worst rounding diff: `ZP5ZQVcC`, lines 719 & 12207, `4,983,775 ms = 1.384 h`). **Zero** duplicate IDs conflict on ratings, winner, victory status, player IDs, turns, increment code, openings, or move text, and **zero** games have `last_move_at < created_at` or `winner`/`victory_status` contradictions.
- **Unrecoverable rounded timestamps:** Outside the 516 recoverable duplicates, **7,068 unique analyzed rated games (`45.70%` of 15,466)** appear *only* in lines `2–9,288`; their exact millisecond timestamps are permanently unrecoverable from this CSV (`6,142 / 12,373` [49.64%] in train; `926 / 3,093` [29.94%] in test).
- **Missing metadata:** No explicit `variant`, `speed`, or Glicko-2 rating deviation (RD) columns exist. Standard chess is supported only indirectly by 365 unique ECO opening codes and SAN move lists.
- **Time controls:** Applying Lichess's modern duration estimate (`base_minutes × 60 + 40 × increment_seconds`) to the 15,467 deduplicated rated games yields 13,429 Rapid-band (86.8%), 2,034 Classical-band (13.2%), and 4 Blitz-band (<0.1%) games. Because Lichess did not separate Rapid from Classical as distinct rating pools during most of 2013–2017 and no explicit speed column exists, this dataset is **not** claimed to be Rapid games only.
- **Player concentration:** Across 19,113 unique deduplicated games there are 15,635 unique player IDs (mean 2.57 games/player, median 1; most active player: 154 games).

### 3.3 Exclusions and Conservation-of-Games Ledger

| Stage | Remaining | Removed | Rule / Explanation |
| --- | ---: | ---: | --- |
| Raw CSV rows | 20,058 | — | Loaded directly from Kaggle CSV |
| Deduplicated by game ID | 19,113 | −945 | Removed duplicate IDs (retained full-precision timestamp when available) |
| Rated games only | 15,467 | −3,646 | Excluded `rated = false` (unrated) |
| Valid timestamps, ratings & outcome | 15,467 | 0 | Zero invalid values encountered |
| Final analyzed sample | **15,466** | −1 | Excluded self-play game (`white_id == black_id`: `rZDhnp9r`) |

Conservation check: `20,058 = 15,466 + 4,592` (exact). Six rated games ending on turn 1 (`turns ≤ 1`) were retained to avoid silently dropping legitimate instant resignations/forfeits, and checked separately in sensitivity analysis.

---

## 4. Methodology

### 4.1 Variables and Outcome Encoding

- **Predictor:** Signed rating difference `d = white_rating − black_rating` (scaled internally as `x = d / 400` for numerical conditioning during optimization; slopes reported per 100 rating points).
- **Categorical outcome:** `white` (White win), `draw` (Draw), `black` (Black win, reference class).
- **Actual White score:** `1.0` (White win), `0.5` (Draw), `0.0` (Black win).

### 4.2 Chronological Train/Test Split & Timestamp Sensitivity Check

Games were ordered by best-available `(created_at_ms, id)` (always preferring full-precision copies over rounded duplicates) and split 80/20 without splitting identical timestamps across the boundary:
- **Training set:** 12,373 games (`80.00%`), `2013-08-17T20:37:48Z` to `2017-08-25T16:11:37Z` (50.36% exact timestamps).
- **Held-out test set:** 3,093 games (`20.00%`), `2017-08-25T16:18:02Z` to `2017-09-04T02:45:43Z` (70.06% exact timestamps).
- **Boundary tie group:** Size 1, assigned to test.

**Timestamp-rounding sensitivity audit:**
- Because all 516 conflicting duplicates recovered exact copies, **0** of the 516 conflicts injected rounding error into our split (a naive deduplication keeping the first CSV row instead of exact timestamps would have shifted **2 games** across the split boundary).
- Among the 7,068 *unrecoverable* rounded games, **10 games (`0.065%` of 15,466; `0.32%` of test)**—all placed in test at `1503680000000` (`2017-08-25T16:53:20Z`)—have a `±5,000,000 ms` (`±1.389 h`) rounding interval straddling the cutoff (`EbDAC4Vx`, `JaqSGaaU`, `M01xj3cN`, `NR5u82W9`, `SC5idnKs`, `SeEEpEXK`, `lCpgR02E`, `osPCRdxJ`, `p80h54Rh`, `urdHwpWQ`).
- **Worst-case lower-bound shift** (all rounded timestamps pushed to `ts − 5M ms`): **20 games** change train/test side (`n_test = 3,093`). **Worst-case upper-bound shift** (`ts + 5M ms`): **0 games** change side.
- Therefore, chronological ordering is exact only for the 54.3% full-precision subset; the **exact-timestamp-only sensitivity check** (`n = 8,398`) confirms virtually identical slope (`+0.4472` vs `+0.4365`), accuracy (`61.90%` vs `61.24%`), and log loss (`0.78307` vs `0.78650`).

### 4.3 Multinomial Logistic Regression

With `black` as reference class:

$$\ln\frac{P(\text{white} \mid d)}{P(\text{black} \mid d)} = \alpha_W + \beta_W \cdot \frac{d}{400}, \qquad \ln\frac{P(\text{draw} \mid d)}{P(\text{black} \mid d)} = \alpha_D + \beta_D \cdot \frac{d}{400}$$

Expected White score is calculated as:

$$\hat{E}[S \mid d] = P(\text{white} \mid d) + 0.5 \cdot P(\text{draw} \mid d)$$

Parameters were fitted by unregularized maximum likelihood using exact damped Newton-Raphson with Armijo backtracking line search (`pipeline/analyze.py`, seed `42`). Optimization converged in **6 iterations** with `max |gradient| = 5.81e-13`. Asymptotic standard errors and Wald statistics were derived from the exact inverse observed Fisher information matrix.

---

## 5. Results

### 5.1 Fitted Model Parameters (Training Set, n = 12,373)

| Contrast | Parameter | Estimate | SE | z-stat | p-value |
| --- | --- | ---: | ---: | ---: | ---: |
| White vs Black | Intercept | +0.0750 | 0.0200 | 3.76 | 0.00017 |
| White vs Black | Slope (per +100 pts) | +0.4365 | 0.0115 | 37.88 | `< 1e-100` |
| Draw vs Black | Intercept | −2.2777 | 0.0457 | −49.85 | `< 1e-100` |
| Draw vs Black | Slope (per +100 pts) | +0.1868 | 0.0234 | 8.00 | `1.29e-15` |

Training likelihood-ratio test vs. intercept-only null: `χ² = 1,979.36` (`df = 2`, `p < 1e-100`); training McFadden pseudo-$R^2$ = `0.09522`; training log loss = `0.76003`.

### 5.2 Held-Out Test Evaluation (n = 3,093)

| Metric | Value | Benchmark / Context |
| --- | ---: | --- |
| Classification accuracy | **61.24%** (1,894 / 3,093) | Exact ratio `61.23505%` rounded half-up (stored JSON: `0.61235`); majority baseline: 49.69% (+11.54 pp) |
| Decisive-game accuracy | **64.38%** | n = 2,942 non-draw games |
| Multiclass log loss (nats) | **0.78650** | Intercept-only null: 0.85376 (−0.06726) |
| Mean neg. log₁₀ likelihood | **0.34157** | Per test game |
| Test McFadden pseudo-$R^2$ | **0.07878** | Relative to training priors |
| Multiclass Brier score | **0.48473** | Lower is better |
| White-score Brier score | **0.20759** | Score ∈ {0, 0.5, 1} |
| Mean predicted vs. actual White score | **0.5170 vs. 0.5213** | Overall bias: +0.00438 |
| Decile Expected Calibration Error (ECE) | **0.02480** (2.48%) | Weighted mean |actual − predicted| |
| Decile Mean Abs. Calibration Error (MACE) | **0.02482** (2.48%) | Unweighted across 10 deciles (`0.02481` from unrounded predictions CSV) |
| Fixed-width (0.10) ECE / MACE | **0.02315** / **0.03116** | 10 equal-width bins |
| Per-class OVR decile ECE (W / D / B) | **0.02107 / 0.00748 / 0.03100** | Distinct from expected-score calibration |
| Per-class OVR Brier (W / D / B) | **0.22061 / 0.04637 / 0.21775** | Sums to multiclass Brier (`0.48473`) |

> **Calibration distinction:** Expected-score calibration checks only `P(White) + 0.5 × P(Draw)` against actual score `{0, 0.5, 1}`. It is **not** equivalent to three-class probability calibration: errors in individual class probabilities can partially cancel in the weighted sum. Here, Black-win probability calibration (`ECE = 0.03100`) is weaker than expected White-score calibration (`ECE = 0.02480`).

### 5.3 Confusion Matrix and Per-Class Draw Diagnostics

| Actual \ Predicted | White win | Draw | Black win | Row total |
| --- | ---: | ---: | ---: | ---: |
| **White win** | 1,101 (71.6%) | 0 (0.0%) | 436 (28.4%) | 1,537 |
| **Draw** | 94 (62.3%) | 0 (0.0%) | 57 (37.7%) | 151 |
| **Black win** | 612 (43.6%) | 0 (0.0%) | 793 (56.4%) | 1,405 |
| **Column total** | 1,807 (58.4%) | 0 (0.0%) | 1,286 (41.6%) | 3,093 |

**Per-class classification metrics (held-out test set, n = 3,093):**

| Class | Support | Actual Share | Predicted | Predicted Share | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| White win | 1,537 | 49.69% | 1,807 | 58.42% | 0.6093 | 0.7163 | 0.6585 |
| Draw | 151 | 4.88% | 0 | 0.00% | 0.0000 | 0.0000 | 0.0000 |
| Black win | 1,405 | 45.43% | 1,286 | 41.58% | 0.6166 | 0.5644 | 0.5894 |

- **Macro F1:** `0.4160`  
- **Weighted F1:** `0.5949`  
- **Balanced Accuracy:** `0.4269`

**Separate draw-prediction diagnostic (does NOT alter primary model):** Across the test set, predicted draw probabilities range from `0.01236` to `0.04776` (median `0.04653`, mean `0.04443` vs. actual `0.04882`), with the fitted curve peaking at `d = −85` (`p_draw = 0.04776`). Even under a separate exploratory threshold rule flagging draws whenever `p_draw ≥ t` (`t ∈ [0.0440, 0.0475]`), draw precision never exceeds `0.0591` and draw F1 never exceeds `0.1010` (`t = 0.0460`: 1,790 predicted draws, TP = 98, P = 0.0547, R = 0.6490, F1 = 0.1010). By contrast, average rating level (excluded from this single-predictor model) correlates clearly with empirical draw rate across the cleaned dataset: `3.91%` below 1400, `3.92%` for 1400–1699, `4.95%` for 1700–1999, and `7.09%` at 2000+.

### 5.4 Expected White-Score Calibration (10 Equal-Frequency Deciles)

| Decile | n | Mean Δ Rating | Mean Predicted | Mean Actual | Residual (Actual − Pred) |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 309 | −343.9 | 0.2208 | 0.2104 | −0.0105 |
| 2 | 309 | −143.5 | 0.3723 | 0.3058 | −0.0664 |
| 3 | 309 | −76.6 | 0.4387 | 0.4434 | +0.0047 |
| 4 | 310 | −37.0 | 0.4794 | 0.4661 | −0.0133 |
| 5 | 309 | −10.3 | 0.5072 | 0.5291 | +0.0220 |
| 6 | 309 | +11.8 | 0.5301 | 0.5583 | +0.0281 |
| 7 | 310 | +39.6 | 0.5588 | 0.5468 | −0.0120 |
| 8 | 309 | +80.6 | 0.6003 | 0.6149 | +0.0146 |
| 9 | 309 | +146.6 | 0.6639 | 0.7071 | +0.0432 |
| 10 | 310 | +331.1 | 0.7973 | 0.8306 | +0.0334 |

### 5.5 Robustness Sensitivity Checks

| Subset | n total | n test | β_W / 100 | Accuracy | Log loss | Decile ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary full sample | 15,466 | 3,093 | +0.4365 | 61.24% | 0.78650 | 0.02480 |
| Exact timestamps only | 8,398 | 1,680 | +0.4472 | 61.90% | 0.78307 | 0.03029 |
| Turns ≥ 2 only | 15,460 | 3,092 | +0.4372 | 61.26% | 0.78647 | 0.02487 |
| Rapid-band only (480–1,499 s) | 13,429 | 2,692 | +0.4360 | 61.03% | 0.78548 | 0.02716 |
| Classical-band only (≥ 1,500 s) | 2,033 | 407 | +0.4353 | 63.39% | 0.79678 | 0.06412 |

---

## 6. Discussion

1. **Empirical Signal vs. Uncertainty:** Rating differences carry substantial predictive information—every +100 rating points favoring White corresponds to a +0.4365 increase in White-vs-Black log-odds (odds ratio ≈ 1.55×)—yet single-game outcomes remain noisy (`test McFadden R² = 0.0788`, accuracy 61.24%). Upsets happen frequently, especially within ±100 rating points.
2. **Modest Color Advantage:** The training-set intercept (`+0.0750`, `p = 0.00017`) implies an expected White score of approximately 51.8% at equal ratings. By contrast, exact-equal-rating games (`d = 0`, `n = 85`: 40 White, 6 Draw, 39 Black; `z = 0.113`, `p = 0.9104`) are far too scarce on their own to isolate color advantage.
3. **Why Accuracy Hides Draw Behavior:** Draws represent just 4.31% of training games (4.88% of test games), so the maximum predicted draw probability across the entire test set is 4.78%. An argmax classifier predicts zero draws. Evaluating multiclass log loss, Brier score, and expected White score ensures draw probabilities are still scored honestly.
4. **Descriptive Calibration Pattern:** Overall expected-score calibration is close (bias +0.0044), but test residuals show a mild S-shape—underdogs slightly underperform predictions (Decile 2 gap −0.0664) and favorites slightly outperform them (Decile 9 gap +0.0432). We report this descriptively rather than asserting statistical significance; plausible causes include minor temporal/player-pool shift between the 2013–August 2017 training window and the late-August 2017 test window.

---

## 7. Limitations

1. **Convenience / selected-user sampling & limited size:** Selected users scraped from Lichess cannot represent the broader Lichess population, and the dataset size (`n = 15,466` analyzed; `3,093` test; `151` test draws; `85` exact-equal-rating games) limits precision in rare outcomes and tail bins.
2. **Player overlap across splits:** 588 players appear in both train and test; **65.79% (2,035 / 3,093)** of held-out test games involve at least one player seen in training, and **8.92% (276 / 3,093)** involve *both* players seen in training. Standard errors assume independent games and are therefore optimistic.
3. **Draw-class prediction weakness:** With a single predictor (`rating_diff`), the model never predicts a draw under argmax (`Macro F1 = 0.4160`, `Balanced Accuracy = 0.4269`), and even aggressive thresholding fails to achieve high draw precision (`≤ 5.9%`).
4. **Collection period, rounded timestamps & temporal skew:** Games span August 2013 – September 2017 (heavily clustered in 2017), and 46.3% of raw rows have timestamps rounded to 6 significant digits (max observed error `1.384 hours`).
5. **Dataset provenance & missing metadata:** Secondary Kaggle CSV export with no `variant`, explicit `speed`, or Glicko-2 rating deviation (RD) fields; provisional ratings cannot be filtered out, and Lichess ratings are **not** FIDE Elo.
6. **Single-predictor scope & generalization limits:** Absolute rating level (where draws rise from `3.9%` below 1400 to `7.1%` at 2000+), time control, opening choice, and non-linear terms are omitted. Results must not be generalized beyond the sampled users and 2013–2017 archive.

---

## 8. Conclusion

In this selected-user archive of 15,466 rated Lichess games from August 2013 to September 2017 (68.4% in 2017; **not** 2025–2026 data), online rating difference carries clear probabilistic signal: a single-feature multinomial logistic regression improves accuracy over the majority-class baseline (61.24% vs. 49.69%), lowers multiclass log loss from 0.85376 to 0.78650 nats, and tracks expected White score (`P(W) + 0.5 × P(D)`) within 2.48% weighted mean absolute error across deciles.

However, the model does **not** provide reliable three-class classification: it predicts **zero draws** under argmax (`Macro F1 = 0.4160`, `Balanced Accuracy = 42.69%`), and even exploratory draw-thresholding achieves precision ≤ 5.91%. White expected-score calibration must be clearly distinguished from both multiclass classification performance and per-class probability calibration (Black OVR ECE = 3.10%). Finally, because the dataset is a non-random convenience sample with 65.8% train/test player overlap, 45.7% unrecoverable Excel-rounded timestamps (10 boundary-ambiguous test games), and missing Glicko-2 RD/volatility fields, these findings do **not** predict FIDE Elo games and must **not** be generalized beyond the sampled users and 2013–2017 archive.

---

## 9. References

1. datasnaek (Mitchell J). *Chess Game Dataset (Lichess)*. Kaggle, CC0: Public Domain. Accessed December 19, 2026. https://www.kaggle.com/datasets/datasnaek/chess
2. Glickman, M. E. (2012). *Example of the Glicko-2 system*. Boston University.
3. Lichess.org. *FAQ — Rating systems and time control duration estimates*.
4. McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (Ed.), *Frontiers in Econometrics* (pp. 105–142). Academic Press.
5. Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3.

---

## 10. Exploratory Secondary Experiment: Adding Average Rating

> **Status: Exploratory only — does not replace or alter the frozen primary baseline (`artifacts/baseline_v1/`).**  
> **Script & artifacts:** `pipeline/secondary_model.py`, `artifacts/secondary_model/`, `pipeline/output/secondary_model/`.

### 10.1 Hypothesis and Experimental Controls

Does `average_rating = (white_rating + black_rating) / 2` provide additional predictive information about rated chess outcomes beyond `rating_difference = white_rating - black_rating`?

- **Primary (frozen):** `Outcome ~ rating_difference`
- **Secondary (exploratory):** `Outcome ~ rating_difference + average_rating`
- **Exact split control:** Verified byte-identical `cleaned_games.csv` hash and exact same 12,373 training / 3,093 test game IDs as `baseline_v1` (0 missing features).
- **Training-only standardization:** `rating_diff` mean `4.69` / SD `226.89`; `average_rating` mean `1578.95` / SD `265.54`. Training Pearson correlation **`r = −0.03380`** (virtually orthogonal — no collinearity).
- **Convergence:** Unregularized multinomial logistic regression (reference: `black`) converged in **6 Newton-Raphson iterations** (`max |gradient| = 6.48e-13`).

### 10.2 Training-Set Parameters (Converted to Per +100 Rating Points)

| Contrast | Predictor | Estimate | SE | z-stat | p-value | Odds Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| White vs Black | `rating_difference` | +0.43632 | 0.01153 | +37.85 | `1.46e-313` | 1.5470 |
| White vs Black | `average_rating` | −0.00620 | 0.00749 | −0.83 | `0.4081` | 0.9938 |
| Draw vs Black | `rating_difference` | +0.18893 | 0.02339 | +8.08 | `6.64e-16` | 1.2080 |
| Draw vs Black | `average_rating` | +0.06777 | 0.01676 | +4.04 | `5.26e-05` | 1.0701 |

Training nested likelihood-ratio test (secondary vs. primary, `df = 2`): **`χ² = 19.3355`, `p = 6.33e-05`** (`AIC`: `18815.74 → 18800.41`, `Δ = −15.34`; `BIC`: `18845.43 → 18844.95`, `Δ = −0.49`). Higher-rated games show higher conditional draw odds relative to Black wins, with essentially no change to the White-vs-Black contrast.

### 10.3 Paired Held-Out Test Comparison (n = 3,093)

| Metric | Primary | Secondary | Δ (Sec − Pri) | Convention | Better |
| --- | ---: | ---: | ---: | --- | --- |
| Accuracy | 0.61235 | 0.60944 | −0.00291 | Higher is better | Primary |
| Multiclass log loss (nats) | 0.78650 | 0.78611 | −0.00039 | Lower is better | Secondary |
| Mean neg. log₁₀ likelihood | 0.34157 | 0.34140 | −0.00017 | Lower is better | Secondary |
| Test McFadden pseudo-R² | 0.07878 | 0.07924 | +0.00046 | Higher is better | Secondary |
| Multiclass Brier score | 0.48473 | 0.48475 | +0.00002 | Lower is better | Primary |
| White-score Brier score | 0.20759 | 0.20765 | +0.00006 | Lower is better | Primary |
| Macro F1 | 0.41595 | 0.41418 | −0.00177 | Higher is better | Primary |
| Weighted F1 | 0.59495 | 0.59236 | −0.00259 | Higher is better | Primary |
| Balanced accuracy | 0.42691 | 0.42502 | −0.00189 | Higher is better | Primary |
| Decile ECE (White score) | 0.02480 | 0.02805 | +0.00325 | Lower is better | Primary |
| Decile MACE (White score) | 0.02481 | 0.02805 | +0.00324 | Lower is better | Primary |
| Draw predictions (of 3,093) | 0 | 0 | 0 | Diagnostic only | — |

Paired per-game test log-loss difference: **`−0.000394` nats** (`SE = 0.000807`, `z = −0.488`, **`p = 0.6258`**; unadjusted for 65.8% player overlap).

**Secondary confusion matrix (`[W, D, B]` actual × predicted):** `[[1089, 0, 448], [93, 0, 58], [609, 0, 796]]`.
- **White win** (support 1,537, pred 1,791): P = `0.60804`, R = `0.70852`, F1 = `0.65445` (vs. primary R = `0.7163`, F1 = `0.6585`).
- **Draw** (support 151, pred **0**): P = `0.00000`, R = `0.00000`, F1 = `0.00000` (unchanged).
- **Black win** (support 1,405, pred 1,302): P = `0.61137`, R = `0.56655`, F1 = `0.58810` (vs. primary R = `0.5644`, F1 = `0.5894`).

### 10.4 Exploratory Interpretation

Average rating shows a **statistically detectable in-sample association** with draw-vs-Black odds (`+0.06777` per +100 avg rating points, `p = 5.26e-05`, widening test `p_draw` range from `[0.01236, 0.04776]` to `[0.01148, 0.08145]` and mean `p_draw` from `0.04443` to `0.04686`), **without** indicating causation—unobserved factors such as opening choices, time-control mix, and player styles differ across rating tiers. On the held-out test set, however, the hypothesis receives **only weak, inconclusive out-of-sample support**: multiclass log loss edges down by just `0.00039` nats (`p = 0.626`), Brier scores are flat, **draw recall remains zero**, and accuracy, Macro F1, Weighted F1, balanced accuracy, and decile ECE all worsen slightly. The primary single-predictor model therefore remains the simpler, frozen baseline.

---

## 11. Statistical Uncertainty & Paired Bootstrap Analysis (Phase 2)

To quantify test-set sampling variability around the frozen primary and exploratory secondary evaluations, `pipeline/uncertainty_analysis.py` executed **`B = 2,000` bootstrap resamples** of the fixed held-out test set (`n = 3,093`) with replacement using a fixed random seed (`42`). Both models were evaluated on the **exact same resampled game indices** to compute paired metric differences.

> **Important scope caveat:** These 95% percentile intervals reflect resampling uncertainty over the *fixed* held-out test set conditional on the already-fitted models. They do **not** capture model-fitting uncertainty, convenience-sampling bias, repeated-player dependence (65.8% train/test overlap), generalization to all Lichess players, or timestamp-rounding uncertainty (10 boundary-ambiguous test games).

### 11.1 Primary Model 95% Percentile Bootstrap CIs

| Metric | Point Estimate | Bootstrap SD | 95% Percentile CI | Defined |
| --- | ---: | ---: | :---: | :---: |
| Accuracy | 0.61235 | 0.00888 | `[0.59554, 0.63013]` | 2,000/2,000 |
| Multiclass log loss (nats) | 0.78650 | 0.01058 | `[0.76527, 0.80637]` | 2,000/2,000 |
| Multiclass Brier score | 0.48473 | 0.00576 | `[0.47277, 0.49564]` | 2,000/2,000 |
| White-score Brier score | 0.20759 | 0.00244 | `[0.20262, 0.21220]` | 2,000/2,000 |
| Macro F1 | 0.41595 | 0.00597 | `[0.40476, 0.42756]` | 2,000/2,000 |
| Weighted F1 | 0.59495 | 0.00911 | `[0.57808, 0.61332]` | 2,000/2,000 |
| Balanced accuracy | 0.42691 | 0.00600 | `[0.41571, 0.43855]` | 2,000/2,000 |

**Per-class zero-denominator convention:** Precision `TP / (TP + FP)` is recorded as undefined (`null`) whenever predicted class count equals zero rather than silently dropped. Because the primary model predicts zero draws across all test games, **Draw precision is undefined in 2,000/2,000 bootstrap replicates**, while Draw recall and Draw F1 equal `0.00000` (`[0.00000, 0.00000]`). For decisive classes in the primary model:
- **White win:** Precision `0.60930 [0.58715, 0.63179]`, Recall `0.71633 [0.69344, 0.73933]`, F1 `0.65849 [0.64002, 0.67745]`.
- **Black win:** Precision `0.61664 [0.59020, 0.64337]`, Recall `0.56441 [0.53904, 0.59066]`, F1 `0.58937 [0.56690, 0.61209]`.

### 11.2 Paired Bootstrap Comparison (`Secondary − Primary`)

| Metric | Δ (`Sec − Pri`) | 95% Percentile CI | Better Direction | CI Includes 0? |
| --- | ---: | :---: | --- | :---: |
| Accuracy | −0.00291 | `[−0.00647, +0.00065]` | Higher better | Yes |
| Multiclass log loss (nats) | −0.00039 | `[−0.00203, +0.00109]` | Lower better | Yes |
| Multiclass Brier score | +0.00002 | `[−0.00033, +0.00034]` | Lower better | Yes |
| White-score Brier score | +0.00006 | `[−0.00007, +0.00017]` | Lower better | Yes |
| Macro F1 | −0.00177 | `[−0.00413, +0.00056]` | Higher better | Yes |
| Weighted F1 | −0.00259 | `[−0.00594, +0.00074]` | Higher better | Yes |
| Balanced accuracy | −0.00189 | `[−0.00436, +0.00050]` | Higher better | Yes |

All seven paired 95% bootstrap confidence intervals span zero, reinforcing the conclusion that adding average player rating does **not** demonstrate reliable out-of-sample improvement over the single-predictor primary baseline. Full machine-readable outputs reside in `pipeline/output/uncertainty/`.

