# Sources and Provenance

## Primary Dataset

- **Title:** Chess Game Dataset (Lichess)
- **Creator / Maintainer:** datasnaek (Mitchell J)
- **Platform:** Kaggle
- **URL:** https://www.kaggle.com/datasets/datasnaek/chess
- **License:** CC0: Public Domain
- **Access Date:** 2026-12-19
- **Local Upload Path:** `public/assets/aistudio/games_e7aadff1.csv` (gitignored; 7,672,655 bytes)
- **Observed Schema:** 20,058 rows, 16 columns (`id`, `rated`, `created_at`, `last_move_at`, `turns`, `victory_status`, `winner`, `increment_code`, `white_id`, `white_rating`, `black_id`, `black_rating`, `moves`, `opening_eco`, `opening_name`, `opening_ply`).
- **Observed Date Range (deduplicated):** `2013-08-17T20:33:53Z` to `2017-09-04T02:45:43Z` (heavily concentrated in 2017).
- **Sampling Limitation:** Collected from selected Lichess users, not randomly sampled from the entire Lichess population. Not representative of all Lichess games.
- **Data Integrity & Provenance Notes:** No missing cells; 945 extra rows from 813 duplicated game IDs. Lines `2–9,288` (`9,287` rows) show Excel 6-significant-digit scientific-notation timestamps and uppercase booleans; lines `9,289–20,059` (`10,771` rows) preserve exact millisecond timestamps and title-case booleans. All 516 conflicting duplicate IDs have exact recoverable copies (`0` analytical conflicts); 7,068 unique analyzed rated games (`45.70%`) remain unrecoverably rounded (10 boundary-ambiguous test games within `±1.389 h`). Consecutive same-player games and a sharp `1500` rating spike (785 White, 763 Black) are consistent with pre-game Lichess Glicko-2 rating snapshots. **Cannot be independently verified from the CSV alone:** exact scraper code, original user-selection list, Glicko-2 RD/volatility/provisional flags, explicit `variant`, and explicit `speed` category.
- **License Verification:** The Kaggle listing for `datasnaek/chess` specifies **CC0: Public Domain**.

## Verified Methodological References

1. **Glickman, M. E. (2012).** *Example of the Glicko-2 system*. Boston University. (Background documentation for the rating system used by Lichess; ratings in this dataset are Lichess online ratings, not FIDE Elo.)
2. **Lichess.org Documentation.** *FAQ — Rating systems and time control duration estimates.* (Documents `estimated_duration = base_seconds + 40 × increment_seconds` and Lichess's use of Glicko-2.)
3. **McFadden, D. (1974).** Conditional logit analysis of qualitative choice behavior. In P. Zarembka (Ed.), *Frontiers in Econometrics* (pp. 105–142). Academic Press. (Foundational formulation of multinomial logit and McFadden's pseudo-$R^2$.)
4. **Brier, G. W. (1950).** Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3. (Proper scoring rule for probabilistic forecast evaluation.)

## Visual Asset Provenance

- **Project Thumbnail (`src/assets/images/project_thumbnail_1797747272798.jpg`, `1376 × 768`, 16:9 JPEG):** AI-generated minimalist editorial illustration depicting a chess king/queen silhouette beside three abstract curves on alabaster paper (`#F9F7F3`). Strictly conceptual motif—contains no text, numbers, logos, or plotted empirical results.

## Notes on Unverified References

No unverified DOIs, page numbers, fabricated citations, or secondary Kaggle mirrors were added. The classic Elo expected-score formula was intentionally **not** used as an empirical model.
