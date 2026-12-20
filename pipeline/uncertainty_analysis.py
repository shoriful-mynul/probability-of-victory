#!/usr/bin/env python3
"""Phase 2 — Statistical Uncertainty and Model Interpretation.

Computes:
1. Paired test-set percentile bootstrap 95% confidence intervals (B = 2,000,
   fixed seed = 42) for both the frozen primary model and the exploratory
   secondary model using identical resampled test-game indices.
2. Per-class precision, recall, and F1 bootstrap summaries with explicit
   tracking of zero-denominator replicates (never silently discarded).
3. Model-based probability tables & smooth curve across the observed training
   rating-difference range, flagging any extrapolation.
4. Structured non-causal coefficient interpretation for both models, including
   the effect of training-only standardization.

Outputs are saved exclusively to pipeline/output/uncertainty/.
Does NOT modify baseline_v1, secondary_model, or src/ files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

CLASSES = ("white", "draw", "black")
CLASS_TO_IDX = {"white": 0, "draw": 1, "black": 2}

BOOTSTRAP_REPS = 2000
RANDOM_SEED = 42

BASELINE_MANIFEST = Path("artifacts/baseline_v1/manifest.json")
BASELINE_RESULTS = Path("artifacts/baseline_v1/outputs/results.json")
BASELINE_PREDS = Path("artifacts/baseline_v1/outputs/test_predictions.csv")
SECONDARY_RESULTS = Path("artifacts/secondary_model/results.json")
SECONDARY_PREDS = Path("pipeline/output/secondary_model/test_predictions.csv")
CLEANED_CSV = Path("pipeline/output/cleaned_games.csv")

OUT_DIR = Path("pipeline/output/uncertainty")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile_linear(sorted_vals: list[float], q: float) -> float:
    """Linearly interpolated percentile matching NumPy's default 'linear' method."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Empty list for percentile.")
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_dist(vals: list[float], undefined_count: int = 0) -> dict[str, Any]:
    if not vals:
        return {
            "defined_count": 0,
            "undefined_count": undefined_count,
            "mean": None,
            "std": None,
            "min": None,
            "ci95_low": None,
            "p25": None,
            "median": None,
            "p75": None,
            "ci95_high": None,
            "max": None,
        }
    s = sorted(vals)
    return {
        "defined_count": len(s),
        "undefined_count": undefined_count,
        "mean": round(statistics.mean(s), 5),
        "std": round(statistics.stdev(s), 5) if len(s) > 1 else 0.0,
        "min": round(s[0], 5),
        "ci95_low": round(percentile_linear(s, 0.025), 5),
        "p25": round(percentile_linear(s, 0.25), 5),
        "median": round(percentile_linear(s, 0.50), 5),
        "p75": round(percentile_linear(s, 0.75), 5),
        "ci95_high": round(percentile_linear(s, 0.975), 5),
        "max": round(s[-1], 5),
    }


def load_preds(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "id": r["id"],
                "y": CLASS_TO_IDX[r["actual"]],
                "yh": CLASS_TO_IDX[r["predicted"]],
                "pw": float(r["p_white"]),
                "pd": float(r["p_draw"]),
                "pb": float(r["p_black"]),
                "ws_pred": float(r["expected_white_score"]),
                "ws_act": float(r["actual_score"]),
            })
    rows.sort(key=lambda r: r["id"])
    return rows


def precompute_scalars(rows: list[dict[str, Any]]) -> list[tuple[int, int, int, float, float, float]]:
    """Precompute (y, yh, correct, nll, brier_mc, brier_ws) per game."""
    out = []
    for r in rows:
        y = r["y"]
        yh = r["yh"]
        probs = (r["pw"], r["pd"], r["pb"])
        py = max(probs[y], 1e-15)
        nll = -math.log(py)
        bmc = sum((probs[k] - (1.0 if y == k else 0.0)) ** 2 for k in range(3))
        bws = (r["ws_pred"] - r["ws_act"]) ** 2
        out.append((y, yh, 1 if y == yh else 0, nll, bmc, bws))
    return out


def compute_metrics_from_indices(
    scalars: list[tuple[int, int, int, float, float, float]],
    indices: list[int],
) -> tuple[dict[str, float], dict[str, dict[str, float | None]]]:
    n = len(indices)
    corr = 0
    ll = 0.0
    bmc = 0.0
    bws = 0.0
    cm = [0, 0, 0, 0, 0, 0, 0, 0, 0]  # 3*y + yh

    for idx in indices:
        y, yh, c, nl, bm, bw = scalars[idx]
        corr += c
        ll += nl
        bmc += bm
        bws += bw
        cm[3 * y + yh] += 1

    per_class: dict[str, dict[str, float | None]] = {}
    f1_for_agg = []
    rec_for_agg = []
    for k, cname in enumerate(CLASSES):
        tp = cm[3 * k + k]
        sup = cm[3 * k] + cm[3 * k + 1] + cm[3 * k + 2]
        pred = cm[k] + cm[3 + k] + cm[6 + k]

        prec = (tp / pred) if pred > 0 else None
        rec = (tp / sup) if sup > 0 else None
        # Standard convention: F1 = 0.0 when TP == 0 and (sup > 0 or pred > 0), undefined only if both 0
        if sup == 0 and pred == 0:
            f1 = None
        elif tp == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * tp / (sup + pred)

        per_class[cname] = {"precision": prec, "recall": rec, "f1": f1}
        f1_for_agg.append(f1 if f1 is not None else 0.0)
        rec_for_agg.append(rec if rec is not None else 0.0)

    macro_f1 = sum(f1_for_agg) / 3.0
    weighted_f1 = (
        sum(
            f1_for_agg[k] * (cm[3 * k] + cm[3 * k + 1] + cm[3 * k + 2])
            for k in range(3)
        )
        / n
    )
    balanced_acc = sum(rec_for_agg) / 3.0

    overall = {
        "accuracy": corr / n,
        "multiclass_log_loss_nat": ll / n,
        "multiclass_brier_score": bmc / n,
        "white_score_brier_score": bws / n,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_acc,
    }
    return overall, per_class


def softmax3(eta0: float, eta1: float) -> tuple[float, float, float]:
    m = max(eta0, eta1, 0.0)
    e0 = math.exp(eta0 - m)
    e1 = math.exp(eta1 - m)
    e2 = math.exp(-m)
    s = e0 + e1 + e2
    return e0 / s, e1 / s, e2 / s


def main() -> int:
    # 1. Verify frozen baseline integrity before running
    manifest = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    for k in ("raw_dataset", "cleaned_dataset"):
        ref = manifest["dataset_reference"][k]
        actual_h = sha256_file(Path(ref["path"]))
        if actual_h != ref["sha256"]:
            raise RuntimeError(f"Hash mismatch on {ref['path']}")

    # 2. Load primary & secondary test predictions (strictly same test IDs, NO train rows!)
    pri_rows = load_preds(BASELINE_PREDS)
    sec_rows = load_preds(SECONDARY_PREDS)
    if len(pri_rows) != 3093 or len(sec_rows) != 3093:
        raise RuntimeError("Unexpected test set size!")
    if [r["id"] for r in pri_rows] != [r["id"] for r in sec_rows]:
        raise RuntimeError("Primary and secondary test IDs do not match!")
    if [r["y"] for r in pri_rows] != [r["y"] for r in sec_rows]:
        raise RuntimeError("Primary and secondary actual labels do not match!")

    test_id_set = {r["id"] for r in pri_rows}

    # Verify observed TRAINING range (strictly excluding test IDs) for extrapolation flags
    tr_diffs: list[float] = []
    tr_avgs: list[float] = []
    with CLEANED_CSV.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["id"] in test_id_set:
                continue
            wr = float(r["white_rating"])
            br = float(r["black_rating"])
            tr_diffs.append(wr - br)
            tr_avgs.append((wr + br) / 2.0)

    assert len(tr_diffs) == 12373
    diff_min, diff_max = min(tr_diffs), max(tr_diffs)
    avg_min, avg_max = min(tr_avgs), max(tr_avgs)

    # 3. Point estimates on original test set (0..n-1)
    n_test = len(pri_rows)
    pri_sc = precompute_scalars(pri_rows)
    sec_sc = precompute_scalars(sec_rows)
    all_idx = list(range(n_test))
    pri_pt, pri_pc_pt = compute_metrics_from_indices(pri_sc, all_idx)
    sec_pt, sec_pc_pt = compute_metrics_from_indices(sec_sc, all_idx)

    # 4. Paired bootstrap (B = 2,000, fixed seed = 42)
    METRIC_DIRS = {
        "accuracy": "higher_is_better",
        "multiclass_log_loss_nat": "lower_is_better",
        "multiclass_brier_score": "lower_is_better",
        "white_score_brier_score": "lower_is_better",
        "macro_f1": "higher_is_better",
        "weighted_f1": "higher_is_better",
        "balanced_accuracy": "higher_is_better",
    }

    pri_reps: dict[str, list[float]] = {k: [] for k in METRIC_DIRS}
    sec_reps: dict[str, list[float]] = {k: [] for k in METRIC_DIRS}
    diff_reps: dict[str, list[float]] = {k: [] for k in METRIC_DIRS}

    pri_pc_reps: dict[str, dict[str, list[float]]] = {
        c: {"precision": [], "recall": [], "f1": []} for c in CLASSES
    }
    pri_pc_undef: dict[str, dict[str, int]] = {
        c: {"precision": 0, "recall": 0, "f1": 0} for c in CLASSES
    }
    sec_pc_reps: dict[str, dict[str, list[float]]] = {
        c: {"precision": [], "recall": [], "f1": []} for c in CLASSES
    }
    sec_pc_undef: dict[str, dict[str, int]] = {
        c: {"precision": 0, "recall": 0, "f1": 0} for c in CLASSES
    }

    rng = random.Random(RANDOM_SEED)
    for _ in range(BOOTSTRAP_REPS):
        idx = rng.choices(all_idx, k=n_test)
        pm, ppc = compute_metrics_from_indices(pri_sc, idx)
        sm, spc = compute_metrics_from_indices(sec_sc, idx)
        for mk in METRIC_DIRS:
            pri_reps[mk].append(pm[mk])
            sec_reps[mk].append(sm[mk])
            diff_reps[mk].append(sm[mk] - pm[mk])
        for c in CLASSES:
            for stat_k in ("precision", "recall", "f1"):
                pv = ppc[c][stat_k]
                if pv is None:
                    pri_pc_undef[c][stat_k] += 1
                else:
                    pri_pc_reps[c][stat_k].append(pv)
                sv = spc[c][stat_k]
                if sv is None:
                    sec_pc_undef[c][stat_k] += 1
                else:
                    sec_pc_reps[c][stat_k].append(sv)

    # 5. Build CI & Paired Comparison Objects with bound checks
    def pack_overall(pt: dict[str, float], reps: dict[str, list[float]]) -> dict[str, Any]:
        out = {}
        for mk, direction in METRIC_DIRS.items():
            s = summarize_dist(reps[mk])
            assert s["ci95_low"] <= s["ci95_high"]
            out[mk] = {
                "point_estimate": round(pt[mk], 5),
                "direction_convention": direction,
                **s,
            }
        return out

    def pack_per_class(
        pc_pt: dict[str, dict[str, float | None]],
        pc_reps: dict[str, dict[str, list[float]]],
        pc_undef: dict[str, dict[str, int]],
    ) -> dict[str, Any]:
        out = {}
        for c in CLASSES:
            out[c] = {}
            for sk in ("precision", "recall", "f1"):
                pv = pc_pt[c][sk]
                s = summarize_dist(pc_reps[c][sk], undefined_count=pc_undef[c][sk])
                out[c][sk] = {
                    "point_estimate": round(pv, 5) if pv is not None else None,
                    **s,
                }
        return out

    paired_comparison = {}
    for mk, direction in METRIC_DIRS.items():
        pt_diff = sec_pt[mk] - pri_pt[mk]
        s = summarize_dist(diff_reps[mk])
        assert s["ci95_low"] <= s["ci95_high"]
        includes_zero = s["ci95_low"] <= 0.0 <= s["ci95_high"]
        paired_comparison[mk] = {
            "primary_point": round(pri_pt[mk], 5),
            "secondary_point": round(sec_pt[mk], 5),
            "diff_secondary_minus_primary": round(pt_diff, 5),
            "direction_convention": direction,
            "diff_definition": "secondary - primary",
            "ci95_low": s["ci95_low"],
            "ci95_high": s["ci95_high"],
            "bootstrap_mean": s["mean"],
            "bootstrap_std": s["std"],
            "ci_includes_zero": includes_zero,
            "point_favors": (
                "secondary"
                if (direction == "higher_is_better" and pt_diff > 0)
                or (direction == "lower_is_better" and pt_diff < 0)
                else ("primary" if pt_diff != 0 else "tie")
            ),
        }

    # 6. Probability Interpretation Tables & Smooth Curve
    pri_res = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))
    sec_res = json.loads(SECONDARY_RESULTS.read_text(encoding="utf-8"))
    theta_pri = pri_res["model"]["theta_scaled_400"]
    theta_sec = sec_res["parameters_standardized"]
    std_cfg = sec_res["config"]["standardization_train_only"]
    md, sd = std_cfg["rating_diff_mean"], std_cfg["rating_diff_std"]
    ma, sa = std_cfg["average_rating_mean"], std_cfg["average_rating_std"]

    sec_vec = [
        theta_sec["white_intercept"]["estimate"],
        theta_sec["white_rating_diff_z"]["estimate"],
        theta_sec["white_average_rating_z"]["estimate"],
        theta_sec["draw_intercept"]["estimate"],
        theta_sec["draw_rating_diff_z"]["estimate"],
        theta_sec["draw_average_rating_z"]["estimate"],
    ]

    def pred_pri(d: float) -> tuple[float, float, float, float]:
        x = d / 400.0
        pw, pd, pb = softmax3(theta_pri[0] + theta_pri[1] * x, theta_pri[2] + theta_pri[3] * x)
        return pw, pd, pb, pw + 0.5 * pd

    def pred_sec(d: float, avg: float) -> tuple[float, float, float, float]:
        zd = (d - md) / sd
        za = (avg - ma) / sa
        pw, pd, pb = softmax3(
            sec_vec[0] + sec_vec[1] * zd + sec_vec[2] * za,
            sec_vec[3] + sec_vec[4] * zd + sec_vec[5] * za,
        )
        return pw, pd, pb, pw + 0.5 * pd

    illustrative_diffs = [-400, -300, -200, -100, 0, 100, 200, 300, 400]
    rep_avgs = [1200, 1500, 1800, 2100]

    prob_table_rows = []
    for d in illustrative_diffs:
        pw, pd, pb, ws = pred_pri(float(d))
        extrap_d = not (diff_min <= d <= diff_max)
        prob_table_rows.append({
            "model": "primary",
            "rating_diff": d,
            "average_rating": "marginal",
            "p_white": round(pw, 5),
            "p_draw": round(pd, 5),
            "p_black": round(pb, 5),
            "expected_white_score": round(ws, 5),
            "in_training_range": not extrap_d,
            "extrapolation": extrap_d,
            "note": "Model-based illustration (not observed frequency)",
        })
    for avg in rep_avgs:
        extrap_a = not (avg_min <= avg <= avg_max)
        for d in illustrative_diffs:
            pw, pd, pb, ws = pred_sec(float(d), float(avg))
            extrap = (not (diff_min <= d <= diff_max)) or extrap_a
            prob_table_rows.append({
                "model": "secondary_exploratory",
                "rating_diff": d,
                "average_rating": avg,
                "p_white": round(pw, 5),
                "p_draw": round(pd, 5),
                "p_black": round(pb, 5),
                "expected_white_score": round(ws, 5),
                "in_training_range": not extrap,
                "extrapolation": extrap,
                "note": "Model-based illustration (not observed frequency)",
            })

    # Smooth primary curve spanning observed training rating-difference range (step 25)
    lo_edge = int(math.ceil(diff_min / 25.0) * 25)
    hi_edge = int(math.floor(diff_max / 25.0) * 25)
    curve_pts = []
    for d in range(lo_edge, hi_edge + 1, 25):
        pw, pd, pb, ws = pred_pri(float(d))
        curve_pts.append({
            "rating_diff": d,
            "p_white": round(pw, 5),
            "p_draw": round(pd, 5),
            "p_black": round(pb, 5),
            "expected_white_score": round(ws, 5),
        })

    # 7. Coefficient Interpretation JSON
    coef_interp = {
        "causality_warning": (
            "All coefficients describe statistical associations in this selected-user Lichess "
            "archive (2013–2017) and must NOT be interpreted as causal effects."
        ),
        "primary_model": {
            "reference_class": "black",
            "formula": "log(P(k)/P(black)) = alpha_k + beta_k * (rating_diff / 400)",
            "per_100_points": pri_res["model"]["parameters_per_100_points"],
            "interpretation": {
                "white_intercept": (
                    "Positive (+0.0750, p = 0.00017): at equal ratings (rating_diff = 0), "
                    "White has slightly higher odds of winning than Black (modest first-move association)."
                ),
                "white_slope_100": (
                    "Positive (+0.4365 per +100 pts, OR = 1.547): higher White rating relative "
                    "to Black strongly increases White-win odds versus Black-win odds."
                ),
                "draw_intercept": (
                    "Strongly negative (-2.2777): draws are much rarer than Black wins at equal ratings."
                ),
                "draw_slope_100": (
                    "Positive (+0.1868 per +100 pts, OR = 1.205): relative to Black wins (reference), "
                    "draws become more likely as White's rating rises relative to Black's. This reflects "
                    "Black-win probability collapsing faster than draw probability, not draws rising monotonically "
                    "at extreme mismatches (p_draw peaks at rating_diff = -85, value 0.04776)."
                ),
            },
        },
        "secondary_exploratory_model": {
            "reference_class": "black",
            "formula": "log(P(k)/P(black)) = alpha_k + b1_k * z(rating_diff) + b2_k * z(average_rating)",
            "per_100_points": sec_res["parameters_raw_per_100_points"],
            "standardized": sec_res["parameters_standardized"],
            "interpretation": {
                "rating_diff_effect": (
                    "Virtually unchanged after adding average_rating (White vs Black: +0.4363 vs +0.4365; "
                    "Draw vs Black: +0.1889 vs +0.1868 per +100 pts), consistent with low feature correlation (r = -0.0338)."
                ),
                "average_rating_white_vs_black": (
                    "Near zero (-0.0062 per +100 pts, p = 0.4081): average player rating does not "
                    "meaningfully alter White-vs-Black win odds in this sample."
                ),
                "average_rating_draw_vs_black": (
                    "Positive (+0.0678 per +100 pts, p = 5.26e-05, OR = 1.070): higher-rated pairings "
                    "show higher conditional draw odds relative to Black wins, though this may reflect "
                    "unobserved differences in opening theory, time-control mix, or player pool rather than causation."
                ),
            },
        },
        "effect_of_standardization": (
            "Training-only z-score standardization rescales slopes from 'per 1 rating point' to "
            "'per 1 training standard deviation' and shifts intercepts to the training-set feature means "
            "(rating_diff = 4.69, average_rating = 1578.95). It improves Newton-Raphson numerical conditioning "
            "and puts predictors on comparable SD units, while leaving fitted probabilities, log-likelihood, "
            "Wald z-statistics, p-values, and test-set predictions mathematically invariant."
        ),
    }

    # 8. Save all separate outputs in pipeline/output/uncertainty/
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    uncertainty_caveats = [
        "These 95% percentile intervals quantify resampling uncertainty over the fixed held-out test set (n = 3,093), conditional on the already-fitted models and predictions.",
        "They do NOT capture model-fitting uncertainty, dataset-selection/convenience-sampling uncertainty, player-overlap dependence (65.8% train/test overlap), generalization to all Lichess players, or timestamp-rounding uncertainty (10 ambiguous boundary test games).",
        "Do not present these as population-representative confidence intervals.",
    ]

    zero_denom_note = (
        "Precision = TP / (TP + FP) is marked undefined (null) when predicted class count is 0 "
        "(occurs in all 2,000 replicates for Draw, since neither model predicts any draws). "
        "Recall = TP / (TP + FN) is undefined when support is 0 (0 replicates here). "
        "F1 = 0.0 when TP = 0 and support > 0 (standard convention, avoiding silent removal); "
        "no resample is silently discarded."
    )

    ci_obj = {
        "bootstrap_replicates": BOOTSTRAP_REPS,
        "random_seed": RANDOM_SEED,
        "test_n": n_test,
        "method": "paired_nonparametric_percentile_bootstrap_with_replacement",
        "no_train_test_mixing_verified": True,
        "zero_denominator_convention": zero_denom_note,
        "uncertainty_caveats": uncertainty_caveats,
        "primary_model": {
            "overall": pack_overall(pri_pt, pri_reps),
            "per_class": pack_per_class(pri_pc_pt, pri_pc_reps, pri_pc_undef),
        },
        "secondary_exploratory_model": {
            "overall": pack_overall(sec_pt, sec_reps),
            "per_class": pack_per_class(sec_pc_pt, sec_pc_reps, sec_pc_undef),
        },
    }

    summary_obj = {
        "bootstrap_replicates": BOOTSTRAP_REPS,
        "random_seed": RANDOM_SEED,
        "primary_overall_summary": {k: summarize_dist(v) for k, v in pri_reps.items()},
        "secondary_overall_summary": {k: summarize_dist(v) for k, v in sec_reps.items()},
        "paired_diff_summary": {k: summarize_dist(v) for k, v in diff_reps.items()},
        "zero_denominator_counts_primary": pri_pc_undef,
        "zero_denominator_counts_secondary": sec_pc_undef,
    }

    paired_obj = {
        "bootstrap_replicates": BOOTSTRAP_REPS,
        "random_seed": RANDOM_SEED,
        "test_n": n_test,
        "same_indices_used_for_both_models": True,
        "interpretation_note": (
            "A better point estimate does not establish statistical improvement. "
            "Formal hypothesis testing is reported separately where executed; these bootstrap "
            "intervals reflect conditional test-set resampling variability only."
        ),
        "uncertainty_caveats": uncertainty_caveats,
        "comparisons": paired_comparison,
    }

    curve_obj = {
        "model": "primary",
        "note": "Model-based probability curve across observed training rating-difference range (not observed frequencies).",
        "observed_training_rating_diff_range": [diff_min, diff_max],
        "observed_training_average_rating_range": [avg_min, avg_max],
        "step": 25,
        "points": curve_pts,
    }

    (OUT_DIR / "confidence_intervals.json").write_text(json.dumps(ci_obj, indent=2), encoding="utf-8")
    (OUT_DIR / "bootstrap_replicates_summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    (OUT_DIR / "paired_comparison.json").write_text(json.dumps(paired_obj, indent=2), encoding="utf-8")
    (OUT_DIR / "probability_curve.json").write_text(json.dumps(curve_obj, indent=2), encoding="utf-8")
    (OUT_DIR / "coefficient_interpretation.json").write_text(json.dumps(coef_interp, indent=2), encoding="utf-8")

    with (OUT_DIR / "probability_table.csv").open("w", encoding="utf-8", newline="") as f:
        cw = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "rating_diff",
                "average_rating",
                "p_white",
                "p_draw",
                "p_black",
                "expected_white_score",
                "in_training_range",
                "extrapolation",
                "note",
            ],
        )
        cw.writeheader()
        cw.writerows(prob_table_rows)

    print("=== PHASE 2 UNCERTAINTY ANALYSIS COMPLETE ===")
    print(f"Bootstrap reps: {BOOTSTRAP_REPS}, seed: {RANDOM_SEED}, test_n: {n_test}")
    print(f"Observed training rating_diff range: [{diff_min:.0f}, {diff_max:.0f}]")
    print(f"Observed training average_rating range: [{avg_min:.1f}, {avg_max:.1f}]")
    print("\nPrimary 95% Percentile Bootstrap CIs:")
    for mk, v in ci_obj["primary_model"]["overall"].items():
        print(f"  {mk:25s}: {v['point_estimate']:.5f} [{v['ci95_low']:.5f}, {v['ci95_high']:.5f}]")
    print("\nPaired Diff (Secondary - Primary) 95% Percentile CIs:")
    for mk, v in paired_comparison.items():
        flag = "includes 0" if v["ci_includes_zero"] else "excludes 0"
        print(f"  {mk:25s}: {v['diff_secondary_minus_primary']:+.5f} [{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}] ({flag}; {v['direction_convention']})")
    print("\nZero-denominator counts (Draw precision undefined in all 2,000 reps):")
    print("  Primary:  ", pri_pc_undef)
    print("  Secondary:", sec_pc_undef)
    print("\nPrimary illustrative probabilities (-400 to +400):")
    for r in prob_table_rows[:9]:
        print(f"  Δ={r['rating_diff']:+4d}: W={r['p_white']:.4f}, D={r['p_draw']:.4f}, B={r['p_black']:.4f}, E[S]={r['expected_white_score']:.4f}, extrap={r['extrapolation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
