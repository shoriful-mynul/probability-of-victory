#!/usr/bin/env python3
"""Reproducible multinomial logistic regression analysis pipeline.

Reads the Kaggle Lichess Chess Game Dataset CSV, runs validation and
exclusion accounting, fits an unregularized multinomial logistic regression
(White win / Draw / Black win) using signed rating difference
(white_rating - black_rating) via exact damped Newton-Raphson MLE, evaluates
the held-out chronological test split, computes expected-score calibration,
confusion matrix, robustness sensitivity checks, and saves compact JSON/CSV
artifacts for the React research website.

Zero external packages required (Python >= 3.10 standard library only).
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

from data_audit import (
    REQUIRED_COLUMNS,
    VALID_WINNERS,
    estimate_lichess_speed,
    is_scientific_notation,
    ms_to_iso,
    parse_bool_strict,
    parse_float,
    parse_int,
    resolve_input_path,
    run_audit,
    sha256_file,
)

# Fixed seed for any deterministic tie-breaking or bootstrap intervals.
RANDOM_SEED = 42

# Canonical outcome class order.
# Reference class for multinomial logit is index 2 ("black").
CLASSES = ("white", "draw", "black")
CLASS_TO_IDX = {"white": 0, "draw": 1, "black": 2}
CLASS_TO_SCORE = {"white": 1.0, "draw": 0.5, "black": 0.0}

# Scale predictor by 400 rating points during optimization for numerical conditioning.
RATING_SCALE = 400.0


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def softmax3(eta0: float, eta1: float) -> tuple[float, float, float]:
    """Numerically stable 3-class softmax with eta2 = 0 (black reference)."""
    m = max(eta0, eta1, 0.0)
    e0 = math.exp(eta0 - m)
    e1 = math.exp(eta1 - m)
    e2 = math.exp(-m)
    s = e0 + e1 + e2
    return e0 / s, e1 / s, e2 / s


def invert_matrix(mat: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan matrix inversion with partial pivoting (for small square matrices)."""
    n = len(mat)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise ValueError("Singular Hessian matrix encountered during inversion.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                aug[r] = [aug[r][j] - factor * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise ValueError("Singular matrix in linear solver.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                aug[r] = [aug[r][j] - factor * aug[col][j] for j in range(n + 1)]
    return [aug[i][n] for i in range(n)]


def fit_multinomial_logit(
    diffs: list[float],
    labels: list[int],
    max_iter: int = 100,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fit unregularized 3-class multinomial logistic regression via damped Newton-Raphson.

    Parameters theta = [alpha_W, beta_W, alpha_D, beta_D], where:
        x = d / 400.0
        log(P(white) / P(black)) = alpha_W + beta_W * x
        log(P(draw)  / P(black)) = alpha_D + beta_D * x
    Returns parameters in both scaled (per 400 pts) and raw (per 1 pt, per 100 pts) units,
    exact standard errors, Wald z-stats, two-sided p-values, 95% CIs, and convergence info.
    """
    n = len(diffs)
    xs = [d / RATING_SCALE for d in diffs]

    # Initialize intercepts at empirical log-odds vs black (reference class)
    counts = [0, 0, 0]
    for y in labels:
        counts[y] += 1
    theta = [
        math.log(max(counts[0], 1) / max(counts[2], 1)),
        0.0,
        math.log(max(counts[1], 1) / max(counts[2], 1)),
        0.0,
    ]

    def nll_grad_hess(th: list[float]) -> tuple[float, list[float], list[list[float]]]:
        a0, b0, a1, b1 = th
        nll = 0.0
        g = [0.0, 0.0, 0.0, 0.0]
        h = [[0.0] * 4 for _ in range(4)]
        for x, y in zip(xs, labels):
            p0, p1, p2 = softmax3(a0 + b0 * x, a1 + b1 * x)
            py = p0 if y == 0 else (p1 if y == 1 else p2)
            nll -= math.log(max(py, 1e-300))

            r0 = p0 - (1.0 if y == 0 else 0.0)
            r1 = p1 - (1.0 if y == 1 else 0.0)
            g[0] += r0
            g[1] += r0 * x
            g[2] += r1
            g[3] += r1 * x

            xx = x * x
            w00 = p0 * (1.0 - p0)
            w11 = p1 * (1.0 - p1)
            w01 = -p0 * p1

            h[0][0] += w00
            h[0][1] += w00 * x
            h[1][1] += w00 * xx

            h[2][2] += w11
            h[2][3] += w11 * x
            h[3][3] += w11 * xx

            h[0][2] += w01
            h[0][3] += w01 * x
            h[1][2] += w01 * x
            h[1][3] += w01 * xx

        # Symmetrize Hessian
        h[1][0] = h[0][1]
        h[2][0] = h[0][2]
        h[2][1] = h[1][2]
        h[3][0] = h[0][3]
        h[3][1] = h[1][3]
        h[3][2] = h[2][3]
        return nll, g, h

    converged = False
    iters = 0
    grad_norm = float("inf")
    nll = float("inf")
    hess: list[list[float]] = []

    for it in range(1, max_iter + 1):
        iters = it
        nll, grad, hess = nll_grad_hess(theta)
        grad_norm = max(abs(v) for v in grad)
        if grad_norm < tol:
            converged = True
            break

        # Newton step with Armijo backtracking line search
        neg_grad = [-v for v in grad]
        step = solve_linear_system(hess, neg_grad)
        slope = sum(g * s for g, s in zip(grad, step))
        step_norm = max(abs(s) for s in step)
        alpha = 1.0
        accepted = False
        while alpha > 1e-12:
            cand = [theta[j] + alpha * step[j] for j in range(4)]
            cand_nll, cand_grad, _ = nll_grad_hess(cand)
            cand_gnorm = max(abs(v) for v in cand_grad)
            if cand_nll <= nll + 1e-4 * alpha * slope or cand_gnorm < grad_norm:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted or step_norm < 1e-11:
            break

    # Final evaluation at solution
    nll, grad, hess = nll_grad_hess(theta)
    grad_norm = max(abs(v) for v in grad)
    rel_grad_norm = grad_norm / max(n, 1)
    converged = grad_norm < tol or rel_grad_norm < 1e-10
    cov = invert_matrix(hess)
    ses = [math.sqrt(max(cov[i][i], 0.0)) for i in range(4)]

    # Null model (intercept-only) log-likelihood on training data
    nll_null = -sum(c * math.log(c / n) for c in counts if c > 0)
    mcfadden_r2 = 1.0 - (nll / nll_null) if nll_null > 0 else 0.0
    lr_stat = 2.0 * (nll_null - nll)
    # Likelihood-ratio test with df = 2 (chi-square df=2 survival fn is exp(-x/2))
    lr_p_value = math.exp(-lr_stat / 2.0)

    def param_entry(name: str, est: float, se: float, scale_div: float = 1.0) -> dict[str, Any]:
        e = est / scale_div
        s = se / scale_div
        z = e / s if s > 0 else 0.0
        p = two_sided_p(z)
        return {
            "name": name,
            "estimate": e,
            "std_error": s,
            "z_stat": z,
            "p_value": p,
            "ci95_low": e - 1.959963984540054 * s,
            "ci95_high": e + 1.959963984540054 * s,
        }

    return {
        "converged": converged,
        "iterations": iters,
        "max_abs_gradient": grad_norm,
        "predictor_scale": RATING_SCALE,
        "reference_class": "black",
        "train_log_likelihood": -nll,
        "train_null_log_likelihood": -nll_null,
        "train_log_loss": nll / n,
        "mcfadden_pseudo_r2": mcfadden_r2,
        "likelihood_ratio_chi2": lr_stat,
        "likelihood_ratio_df": 2,
        "likelihood_ratio_p_value": lr_p_value,
        "train_aic": 2.0 * 4 + 2.0 * nll,
        "train_bic": 4.0 * math.log(n) + 2.0 * nll,
        "theta_scaled_400": theta,
        "covariance_scaled_400": cov,
        "parameters_per_400_points": {
            "white_intercept": param_entry("white_intercept", theta[0], ses[0]),
            "white_slope_400": param_entry("white_slope_400", theta[1], ses[1]),
            "draw_intercept": param_entry("draw_intercept", theta[2], ses[2]),
            "draw_slope_400": param_entry("draw_slope_400", theta[3], ses[3]),
        },
        "parameters_per_100_points": {
            "white_intercept": param_entry("white_intercept", theta[0], ses[0], 1.0),
            "white_slope_100": param_entry("white_slope_100", theta[1], ses[1], 4.0),
            "draw_intercept": param_entry("draw_intercept", theta[2], ses[2], 1.0),
            "draw_slope_100": param_entry("draw_slope_100", theta[3], ses[3], 4.0),
        },
        "parameters_per_1_point": {
            "white_intercept": param_entry("white_intercept", theta[0], ses[0], 1.0),
            "white_slope_1": param_entry("white_slope_1", theta[1], ses[1], 400.0),
            "draw_intercept": param_entry("draw_intercept", theta[2], ses[2], 1.0),
            "draw_slope_1": param_entry("draw_slope_1", theta[3], ses[3], 400.0),
        },
    }


def predict_proba(theta: list[float], diff: float) -> tuple[float, float, float]:
    x = diff / RATING_SCALE
    return softmax3(theta[0] + theta[1] * x, theta[2] + theta[3] * x)


def expected_white_score(p_white: float, p_draw: float) -> float:
    return p_white + 0.5 * p_draw


def evaluate_predictions(
    records: list[dict[str, Any]],
    theta: list[float],
    train_class_priors: list[float],
    n_bins: int = 10,
) -> dict[str, Any]:
    n = len(records)
    log_loss_sum = 0.0
    log_loss_base10_sum = 0.0
    null_log_loss_sum = 0.0
    brier_multiclass_sum = 0.0
    brier_score_sum = 0.0
    correct = 0

    # Majority class from training priors
    majority_idx = max(range(3), key=lambda k: train_class_priors[k])
    majority_correct = 0

    # Confusion matrix: rows = actual [white, draw, black], cols = predicted [white, draw, black]
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    pred_counts = [0, 0, 0]
    actual_counts = [0, 0, 0]

    preds: list[dict[str, Any]] = []
    for r in records:
        d = r["rating_diff"]
        y = CLASS_TO_IDX[r["winner"]]
        s_actual = r["white_score"]
        p0, p1, p2 = predict_proba(theta, d)
        probs = (p0, p1, p2)
        p_y = max(probs[y], 1e-15)

        log_loss_sum -= math.log(p_y)
        log_loss_base10_sum -= math.log10(p_y)
        null_log_loss_sum -= math.log(max(train_class_priors[y], 1e-15))

        for k in range(3):
            target = 1.0 if y == k else 0.0
            brier_multiclass_sum += (probs[k] - target) ** 2

        s_pred = expected_white_score(p0, p1)
        brier_score_sum += (s_pred - s_actual) ** 2

        y_hat = max(range(3), key=lambda k: probs[k])
        if y_hat == y:
            correct += 1
        if majority_idx == y:
            majority_correct += 1

        cm[y][y_hat] += 1
        pred_counts[y_hat] += 1
        actual_counts[y] += 1

        preds.append({
            "id": r["id"],
            "created_at_ms": r["created_at_ms"],
            "rating_diff": d,
            "actual": r["winner"],
            "actual_score": s_actual,
            "predicted": CLASSES[y_hat],
            "p_white": p0,
            "p_draw": p1,
            "p_black": p2,
            "expected_white_score": s_pred,
        })

    # Calibration 1: Equal-frequency (decile) bins of predicted White expected score
    sorted_by_pred = sorted(preds, key=lambda p: (p["expected_white_score"], p["rating_diff"]))
    decile_bins: list[dict[str, Any]] = []
    ece_weighted_abs = 0.0
    for b in range(n_bins):
        lo = (b * n) // n_bins
        hi = ((b + 1) * n) // n_bins
        chunk = sorted_by_pred[lo:hi]
        if not chunk:
            continue
        cnt = len(chunk)
        mean_pred = sum(x["expected_white_score"] for x in chunk) / cnt
        mean_act = sum(x["actual_score"] for x in chunk) / cnt
        gap = mean_act - mean_pred
        ece_weighted_abs += abs(gap) * cnt
        # Standard error of actual score in bin
        var_act = statistics.variance([x["actual_score"] for x in chunk]) if cnt > 1 else 0.0
        se_act = math.sqrt(var_act / cnt)
        decile_bins.append({
            "bin": b + 1,
            "n": cnt,
            "pred_min": round(chunk[0]["expected_white_score"], 4),
            "pred_max": round(chunk[-1]["expected_white_score"], 4),
            "mean_predicted_score": round(mean_pred, 4),
            "mean_actual_score": round(mean_act, 4),
            "residual_actual_minus_pred": round(gap, 4),
            "abs_gap": round(abs(gap), 4),
            "actual_se": round(se_act, 4),
            "actual_ci95_low": round(max(0.0, mean_act - 1.96 * se_act), 4),
            "actual_ci95_high": round(min(1.0, mean_act + 1.96 * se_act), 4),
            "mean_rating_diff": round(sum(x["rating_diff"] for x in chunk) / cnt, 1),
        })

    decile_ece = ece_weighted_abs / n
    decile_mace = sum(b["abs_gap"] for b in decile_bins) / len(decile_bins)

    # Calibration 2: Fixed equal-width bins [0.0, 0.1, ..., 1.0]
    fixed_bins: list[dict[str, Any]] = []
    fixed_ece_sum = 0.0
    for b in range(n_bins):
        lo_p = b / n_bins
        hi_p = (b + 1) / n_bins
        chunk = [
            x
            for x in preds
            if (lo_p <= x["expected_white_score"] < hi_p)
            or (b == n_bins - 1 and x["expected_white_score"] == 1.0)
        ]
        if not chunk:
            continue
        cnt = len(chunk)
        mean_pred = sum(x["expected_white_score"] for x in chunk) / cnt
        mean_act = sum(x["actual_score"] for x in chunk) / cnt
        gap = mean_act - mean_pred
        fixed_ece_sum += abs(gap) * cnt
        var_act = statistics.variance([x["actual_score"] for x in chunk]) if cnt > 1 else 0.0
        se_act = math.sqrt(var_act / cnt)
        fixed_bins.append({
            "bin_label": f"{lo_p:.1f}–{hi_p:.1f}",
            "bin_low": round(lo_p, 2),
            "bin_high": round(hi_p, 2),
            "n": cnt,
            "mean_predicted_score": round(mean_pred, 4),
            "mean_actual_score": round(mean_act, 4),
            "residual_actual_minus_pred": round(gap, 4),
            "abs_gap": round(abs(gap), 4),
            "actual_se": round(se_act, 4),
            "actual_ci95_low": round(max(0.0, mean_act - 1.96 * se_act), 4),
            "actual_ci95_high": round(min(1.0, mean_act + 1.96 * se_act), 4),
        })

    # Calibration 3: 3-class probabilities binned by rating difference bands
    diff_bands = [
        ("<= -300", lambda d: d <= -300),
        ("-299 to -200", lambda d: -299 <= d <= -200),
        ("-199 to -100", lambda d: -199 <= d <= -100),
        ("-99 to -50", lambda d: -99 <= d <= -50),
        ("-49 to -1", lambda d: -49 <= d <= -1),
        ("0", lambda d: d == 0),
        ("+1 to +49", lambda d: 1 <= d <= 49),
        ("+50 to +99", lambda d: 50 <= d <= 99),
        ("+100 to +199", lambda d: 100 <= d <= 199),
        ("+200 to +299", lambda d: 200 <= d <= 299),
        (">= +300", lambda d: d >= 300),
    ]
    rating_band_calibration: list[dict[str, Any]] = []
    for label, fn in diff_bands:
        chunk = [x for x in preds if fn(x["rating_diff"])]
        if not chunk:
            continue
        cnt = len(chunk)
        rating_band_calibration.append({
            "band": label,
            "n": cnt,
            "mean_diff": round(sum(x["rating_diff"] for x in chunk) / cnt, 1),
            "actual_white_rate": round(sum(1 for x in chunk if x["actual"] == "white") / cnt, 4),
            "actual_draw_rate": round(sum(1 for x in chunk if x["actual"] == "draw") / cnt, 4),
            "actual_black_rate": round(sum(1 for x in chunk if x["actual"] == "black") / cnt, 4),
            "pred_white_rate": round(sum(x["p_white"] for x in chunk) / cnt, 4),
            "pred_draw_rate": round(sum(x["p_draw"] for x in chunk) / cnt, 4),
            "pred_black_rate": round(sum(x["p_black"] for x in chunk) / cnt, 4),
            "actual_white_score": round(sum(x["actual_score"] for x in chunk) / cnt, 4),
            "pred_white_score": round(sum(x["expected_white_score"] for x in chunk) / cnt, 4),
        })

    # Calibration 4: Class-level ECE (one-vs-rest)
    class_calibration_mae: dict[str, float] = {}
    for k, cname in enumerate(CLASSES):
        p_key = f"p_{cname}"
        sorted_k = sorted(preds, key=lambda x: x[p_key])
        w_abs = 0.0
        for b in range(n_bins):
            lo = (b * n) // n_bins
            hi = ((b + 1) * n) // n_bins
            chunk = sorted_k[lo:hi]
            if not chunk:
                continue
            mp = sum(x[p_key] for x in chunk) / len(chunk)
            ma = sum(1.0 if x["actual"] == cname else 0.0 for x in chunk) / len(chunk)
            w_abs += abs(ma - mp) * len(chunk)
        class_calibration_mae[cname] = round(w_abs / n, 5)

    # Check non-zero predicted draws
    mean_p_white = sum(x["p_white"] for x in preds) / n
    mean_p_draw = sum(x["p_draw"] for x in preds) / n
    mean_p_black = sum(x["p_black"] for x in preds) / n
    mean_pred_score = sum(x["expected_white_score"] for x in preds) / n
    mean_actual_score = sum(x["actual_score"] for x in preds) / n
    max_p_draw = max(x["p_draw"] for x in preds)

    # Decisive-only accuracy (subset where actual winner != draw)
    decisive = [x for x in preds if x["actual"] != "draw"]
    decisive_correct = sum(1 for x in decisive if x["predicted"] == x["actual"])

    return {
        "metrics": {
            "n_test": n,
            "accuracy": round(correct / n, 5),
            "correct_predictions": correct,
            "majority_class_baseline": CLASSES[majority_idx],
            "majority_class_accuracy": round(majority_correct / n, 5),
            "accuracy_gain_over_majority": round((correct - majority_correct) / n, 5),
            "decisive_games_n": len(decisive),
            "decisive_accuracy": round(decisive_correct / len(decisive), 5) if decisive else 0.0,
            "log_loss_nat": round(log_loss_sum / n, 5),
            "null_log_loss_nat": round(null_log_loss_sum / n, 5),
            "log_loss_reduction_nat": round((null_log_loss_sum - log_loss_sum) / n, 5),
            "mean_neg_log10_likelihood": round(log_loss_base10_sum / n, 5),
            "test_mcfadden_pseudo_r2": round(1.0 - (log_loss_sum / null_log_loss_sum), 5),
            "multiclass_brier_score": round(brier_multiclass_sum / n, 5),
            "white_score_brier_score": round(brier_score_sum / n, 5),
            "expected_white_score_mean": round(mean_pred_score, 5),
            "actual_white_score_mean": round(mean_actual_score, 5),
            "overall_score_bias_actual_minus_pred": round(mean_actual_score - mean_pred_score, 5),
            "decile_ece_white_score": round(decile_ece, 5),
            "decile_mace_white_score": round(decile_mace, 5),
            "fixed_width_ece_white_score": round(fixed_ece_sum / n, 5),
            "class_decile_ece": class_calibration_mae,
            "mean_predicted_probs": {
                "white": round(mean_p_white, 5),
                "draw": round(mean_p_draw, 5),
                "black": round(mean_p_black, 5),
            },
            "max_predicted_draw_prob": round(max_p_draw, 5),
            "draws_ever_argmax": pred_counts[1] > 0,
        },
        "outcome_distribution": {
            cname: {
                "count": actual_counts[k],
                "share": round(actual_counts[k] / n, 5),
            }
            for k, cname in enumerate(CLASSES)
        },
        "predicted_class_distribution": {
            cname: {
                "count": pred_counts[k],
                "share": round(pred_counts[k] / n, 5),
            }
            for k, cname in enumerate(CLASSES)
        },
        "confusion_matrix": {
            "labels": list(CLASSES),
            "rows_meaning": "actual",
            "cols_meaning": "predicted",
            "counts": cm,
            "row_normalized": [
                [round(cm[i][j] / actual_counts[i], 4) if actual_counts[i] > 0 else 0.0 for j in range(3)]
                for i in range(3)
            ],
        },
        "calibration_decile_bins": decile_bins,
        "calibration_fixed_bins": fixed_bins,
        "rating_band_calibration": rating_band_calibration,
        "predictions": preds,
    }


def chronological_atomic_split(
    records: list[dict[str, Any]],
    train_fraction: float = 0.80,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Split chronologically by created_at_ms without splitting tied timestamps."""
    ordered = sorted(records, key=lambda r: (r["created_at_ms"], r["id"]))
    n = len(ordered)
    target_idx = int(round(train_fraction * n))
    boundary_ts = ordered[target_idx]["created_at_ms"]

    # Choose between placing the tied boundary group in train vs test (pick closest to 80%)
    lt_idx = sum(1 for r in ordered if r["created_at_ms"] < boundary_ts)
    le_idx = sum(1 for r in ordered if r["created_at_ms"] <= boundary_ts)
    split_idx = lt_idx if abs(lt_idx - target_idx) <= abs(le_idx - target_idx) else le_idx

    train = ordered[:split_idx]
    test = ordered[split_idx:]
    tie_group_size = le_idx - lt_idx

    # Verify zero overlap in timestamps
    max_train_ts = max(r["created_at_ms"] for r in train)
    min_test_ts = min(r["created_at_ms"] for r in test)
    assert max_train_ts < min_test_ts, "Chronological atomic split invariant violated!"

    meta = {
        "strategy": "chronological_atomic_timestamp_80_20",
        "target_train_fraction": train_fraction,
        "actual_train_fraction": round(len(train) / n, 5),
        "actual_test_fraction": round(len(test) / n, 5),
        "n_total": n,
        "n_train": len(train),
        "n_test": len(test),
        "boundary_tie_group_size": tie_group_size,
        "boundary_group_assigned_to": "test" if split_idx == lt_idx else "train",
        "train_start_utc": ms_to_iso(train[0]["created_at_ms"]),
        "train_end_utc": ms_to_iso(train[-1]["created_at_ms"]),
        "test_start_utc": ms_to_iso(test[0]["created_at_ms"]),
        "test_end_utc": ms_to_iso(test[-1]["created_at_ms"]),
        "train_exact_ts_share": round(sum(1 for r in train if not r["ts_is_sci"]) / len(train), 4),
        "test_exact_ts_share": round(sum(1 for r in test if not r["ts_is_sci"]) / len(test), 4),
        "limitation": (
            "46% of raw rows had timestamps rounded to 6 significant digits in scientific "
            "notation (e.g., 1.50421E+12, ~10M ms / ~2.8-hour buckets) during upstream CSV export. "
            "Deduplication preserves full-precision timestamps whenever available; identical "
            "timestamps are never split across train and test. Additionally, games are heavily "
            "concentrated in 2017 rather than uniformly spread over 2013–2017."
        ),
    }
    return train, test, meta


def compute_histogram(values: list[float], bin_width: int, lo: int, hi: int) -> list[dict[str, Any]]:
    bins: list[dict[str, Any]] = []
    edges = list(range(lo, hi, bin_width))
    for e in edges:
        if e == edges[0]:
            cnt = sum(1 for v in values if v < e + bin_width)
            label = f"<{e + bin_width}"
        elif e == edges[-1]:
            cnt = sum(1 for v in values if v >= e)
            label = f"≥{e}"
        else:
            cnt = sum(1 for v in values if e <= v < e + bin_width)
            label = f"{e}–{e + bin_width - 1}"
        bins.append({"bin_start": e, "bin_end": e + bin_width, "label": label, "count": cnt})
    return bins


def build_curve(theta: list[float], lo: int = -800, hi: int = 800, step: int = 25) -> list[dict[str, float]]:
    pts: list[dict[str, float]] = []
    for d in range(lo, hi + 1, step):
        p0, p1, p2 = predict_proba(theta, float(d))
        pts.append({
            "rating_diff": d,
            "p_white": round(p0, 5),
            "p_draw": round(p1, 5),
            "p_black": round(p2, 5),
            "expected_white_score": round(expected_white_score(p0, p1), 5),
        })
    return pts


def run_pipeline(input_path: Path, out_dir: Path, web_data_dir: Path) -> dict[str, Any]:
    random.seed(RANDOM_SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    web_data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run full raw data audit first
    audit = run_audit(input_path)
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # 2. Load raw CSV and track every exclusion explicitly
    with input_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        raw_rows = list(reader)

    raw_count = len(raw_rows)

    # Step 2a: Deduplicate by game id, preferring full-precision timestamps
    by_id: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in raw_rows:
        by_id[r["id"].strip()].append(r)

    dedup_rows: list[dict[str, str]] = []
    for gid, recs in by_id.items():
        preferred = sorted(
            recs,
            key=lambda r: (1 if is_scientific_notation(r["created_at"]) else 0, r["rated"]),
        )[0]
        dedup_rows.append(preferred)

    excluded_duplicate_ids = raw_count - len(dedup_rows)

    # Step 2b: Apply explicit sequential eligibility rules with conservation accounting
    exclusions = {
        "duplicate_game_id": excluded_duplicate_ids,
        "unrated_games": 0,
        "invalid_rated_flag": 0,
        "invalid_timestamp": 0,
        "invalid_rating": 0,
        "invalid_outcome": 0,
        "self_play_same_player_id": 0,
    }

    cleaned: list[dict[str, Any]] = []
    for r in dedup_rows:
        rated_val = parse_bool_strict(r["rated"])
        if rated_val is None:
            exclusions["invalid_rated_flag"] += 1
            continue
        if not rated_val:
            exclusions["unrated_games"] += 1
            continue

        ts = parse_float(r["created_at"])
        if ts is None or ts <= 0:
            exclusions["invalid_timestamp"] += 1
            continue

        wr = parse_int(r["white_rating"])
        br = parse_int(r["black_rating"])
        if wr is None or br is None or wr <= 0 or br <= 0:
            exclusions["invalid_rating"] += 1
            continue

        winner = r["winner"].strip().lower()
        if winner not in VALID_WINNERS:
            exclusions["invalid_outcome"] += 1
            continue

        wid = r["white_id"].strip()
        bid = r["black_id"].strip()
        if wid == bid:
            exclusions["self_play_same_player_id"] += 1
            continue

        speed_band, est_sec = estimate_lichess_speed(r["increment_code"])
        turns = parse_int(r["turns"]) or 0
        cleaned.append({
            "id": r["id"].strip(),
            "created_at_ms": ts,
            "created_at_utc": ms_to_iso(ts),
            "ts_is_sci": is_scientific_notation(r["created_at"]),
            "rated": True,
            "victory_status": r["victory_status"].strip().lower(),
            "winner": winner,
            "white_score": CLASS_TO_SCORE[winner],
            "white_id": wid,
            "black_id": bid,
            "white_rating": wr,
            "black_rating": br,
            "rating_diff": wr - br,
            "turns": turns,
            "increment_code": r["increment_code"].strip(),
            "estimated_speed_band": speed_band,
            "estimated_duration_sec": est_sec if est_sec is not None else -1,
            "opening_eco": r["opening_eco"].strip(),
        })

    total_excluded = sum(exclusions.values())
    assert raw_count == len(cleaned) + total_excluded, "Conservation of games failed!"

    # Save cleaned dataset CSV (gitignored)
    cleaned_csv_path = out_dir / "cleaned_games.csv"
    fieldnames = [
        "id",
        "created_at_ms",
        "created_at_utc",
        "ts_is_sci",
        "rated",
        "victory_status",
        "winner",
        "white_score",
        "white_id",
        "black_id",
        "white_rating",
        "black_rating",
        "rating_diff",
        "turns",
        "increment_code",
        "estimated_speed_band",
        "estimated_duration_sec",
        "opening_eco",
    ]
    with cleaned_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned)

    # 3. Chronological atomic 80/20 split
    train, test, split_meta = chronological_atomic_split(cleaned, train_fraction=0.80)

    train_counts = [sum(1 for r in train if r["winner"] == c) for c in CLASSES]
    train_priors = [c / len(train) for c in train_counts]
    test_counts = [sum(1 for r in test if r["winner"] == c) for c in CLASSES]
    all_counts = [sum(1 for r in cleaned if r["winner"] == c) for c in CLASSES]

    # 4. Fit multinomial logistic regression on TRAIN only
    model = fit_multinomial_logit(
        [float(r["rating_diff"]) for r in train],
        [CLASS_TO_IDX[r["winner"]] for r in train],
    )
    if not model["converged"]:
        raise RuntimeError(
            f"Multinomial logistic regression did not converge (grad={model['max_abs_gradient']})."
        )

    # 5. Evaluate on held-out TEST split
    evaluation = evaluate_predictions(test, model["theta_scaled_400"], train_priors, n_bins=10)

    # Save full test predictions CSV (compact local artifact)
    preds_csv_path = out_dir / "test_predictions.csv"
    with preds_csv_path.open("w", encoding="utf-8", newline="") as f:
        pw = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "created_at_ms",
                "rating_diff",
                "actual",
                "actual_score",
                "predicted",
                "p_white",
                "p_draw",
                "p_black",
                "expected_white_score",
            ],
        )
        pw.writeheader()
        for row in evaluation["predictions"]:
            pw.writerow({
                **row,
                "p_white": f"{row['p_white']:.6f}",
                "p_draw": f"{row['p_draw']:.6f}",
                "p_black": f"{row['p_black']:.6f}",
                "expected_white_score": f"{row['expected_white_score']:.6f}",
            })

    # 6. Robustness sensitivity checks (fit on train subset, eval on test subset)
    def run_subset_check(label: str, description: str, pred_fn) -> dict[str, Any]:
        sub_all = [r for r in cleaned if pred_fn(r)]
        sub_tr, sub_te, _ = chronological_atomic_split(sub_all, train_fraction=0.80)
        sub_priors = [sum(1 for r in sub_tr if r["winner"] == c) / len(sub_tr) for c in CLASSES]
        sub_m = fit_multinomial_logit(
            [float(r["rating_diff"]) for r in sub_tr],
            [CLASS_TO_IDX[r["winner"]] for r in sub_tr],
        )
        sub_ev = evaluate_predictions(sub_te, sub_m["theta_scaled_400"], sub_priors, n_bins=10)
        return {
            "label": label,
            "description": description,
            "n_total": len(sub_all),
            "n_train": len(sub_tr),
            "n_test": len(sub_te),
            "accuracy": sub_ev["metrics"]["accuracy"],
            "log_loss_nat": sub_ev["metrics"]["log_loss_nat"],
            "decile_ece_white_score": sub_ev["metrics"]["decile_ece_white_score"],
            "white_slope_100": round(sub_m["parameters_per_100_points"]["white_slope_100"]["estimate"], 4),
            "draw_slope_100": round(sub_m["parameters_per_100_points"]["draw_slope_100"]["estimate"], 4),
            "mcfadden_r2_train": round(sub_m["mcfadden_pseudo_r2"], 4),
        }

    sensitivity_checks = [
        run_subset_check(
            "Exact timestamps only",
            "Excludes rows with scientific-notation rounded created_at timestamps.",
            lambda r: not r["ts_is_sci"],
        ),
        run_subset_check(
            "Turns ≥ 2 only",
            "Excludes 6 rated games ending on turn 1 (instant resign/timeout).",
            lambda r: r["turns"] >= 2,
        ),
        run_subset_check(
            "Rapid-band only (480–1499s)",
            "Modern Lichess Rapid formula (base×60 + 40×inc in 480–1499s).",
            lambda r: r["estimated_speed_band"] == "rapid_band",
        ),
        run_subset_check(
            "Classical-band only (≥1500s)",
            "Modern Lichess Classical formula (base×60 + 40×inc ≥ 1500s).",
            lambda r: r["estimated_speed_band"] == "classical_band",
        ),
    ]

    # 7. Descriptive distributions for charts
    diff_vals = [float(r["rating_diff"]) for r in cleaned]
    avg_rating_vals = [(r["white_rating"] + r["black_rating"]) / 2.0 for r in cleaned]
    win_status_cleaned = collections.Counter(r["victory_status"] for r in cleaned)

    # Monthly / period histogram for timestamp concentration chart
    period_counts = collections.Counter(
        r["created_at_utc"][:7] for r in cleaned
    )
    # Collapse pre-2016 into yearly buckets for readability, keep 2017 monthly
    temporal_bars: list[dict[str, Any]] = []
    pre_2017_years = collections.Counter()
    months_2017 = collections.Counter()
    for ym, cnt in sorted(period_counts.items()):
        if ym < "2017-01":
            pre_2017_years[ym[:4]] += cnt
        else:
            months_2017[ym] += cnt
    for yr in sorted(pre_2017_years):
        temporal_bars.append({"period": yr, "count": pre_2017_years[yr], "granularity": "year"})
    for ym in sorted(months_2017):
        temporal_bars.append({"period": ym, "count": months_2017[ym], "granularity": "month"})

    # Check player overlap between train and test (important leakage / dependence note!)
    train_players = {r["white_id"] for r in train} | {r["black_id"] for r in train}
    test_players = {r["white_id"] for r in test} | {r["black_id"] for r in test}
    overlap_players = train_players & test_players
    test_games_with_seen_player = sum(
        1 for r in test if r["white_id"] in train_players or r["black_id"] in train_players
    )

    # Check exact equal-rating White advantage (d == 0)
    equal_rating_games = [r for r in cleaned if r["rating_diff"] == 0]
    eq_w = sum(1 for r in equal_rating_games if r["winner"] == "white")
    eq_d = sum(1 for r in equal_rating_games if r["winner"] == "draw")
    eq_b = sum(1 for r in equal_rating_games if r["winner"] == "black")
    eq_n = len(equal_rating_games)
    # Exact binomial test / normal approx on decisive equal-rating games for White vs 0.5
    eq_dec = eq_w + eq_b
    eq_z = (eq_w - 0.5 * eq_dec) / math.sqrt(0.25 * eq_dec) if eq_dec > 0 else 0.0
    eq_p = two_sided_p(eq_z) if eq_dec > 0 else 1.0

    # Assemble compact JSON payload for React website
    results_payload: dict[str, Any] = {
        "status": "complete",
        "schema_version": "1.0.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "random_seed": RANDOM_SEED,
        "project": {
            "title": "The Probability of Victory: How Predictive Are Online Chess Ratings?",
            "research_question": (
                "How well does the difference between two players' online ratings predict "
                "the outcome of a rated chess game?"
            ),
            "dataset_name": "Chess Game Dataset (Lichess)",
            "dataset_author": "datasnaek (Mitchell J)",
            "dataset_url": "https://www.kaggle.com/datasets/datasnaek/chess",
            "dataset_license": "CC0: Public Domain",
            "access_date": "2026-12-19",
            "input_sha256": audit["source"]["sha256"],
            "input_file_size_bytes": audit["source"]["file_size_bytes"],
        },
        "sample_flow": {
            "raw_rows": raw_count,
            "unique_ids": audit["dimensions"]["unique_game_ids"],
            "exclusions": exclusions,
            "total_excluded": total_excluded,
            "analyzed_games": len(cleaned),
            "conservation_verified": raw_count == len(cleaned) + total_excluded,
            "steps": [
                {"stage": "Raw CSV rows", "count": raw_count, "removed": 0, "reason": "Loaded from Kaggle Lichess dataset"},
                {"stage": "Deduplicated by game ID", "count": raw_count - exclusions["duplicate_game_id"], "removed": exclusions["duplicate_game_id"], "reason": "Duplicate game IDs (kept full-precision timestamp when available)"},
                {"stage": "Rated games only", "count": raw_count - exclusions["duplicate_game_id"] - exclusions["unrated_games"] - exclusions["invalid_rated_flag"], "removed": exclusions["unrated_games"] + exclusions["invalid_rated_flag"], "reason": "Excluded unrated games (rated = false)"},
                {"stage": "Valid timestamps, ratings & outcome", "count": len(cleaned) + exclusions["self_play_same_player_id"], "removed": exclusions["invalid_timestamp"] + exclusions["invalid_rating"] + exclusions["invalid_outcome"], "reason": "Zero invalid records encountered"},
                {"stage": "Final analyzed sample", "count": len(cleaned), "removed": exclusions["self_play_same_player_id"], "reason": "Excluded self-play game (white_id == black_id: rZDhnp9r)"},
            ],
        },
        "split": {
            **split_meta,
            "train_players_unique": len(train_players),
            "test_players_unique": len(test_players),
            "overlapping_players": len(overlap_players),
            "test_games_with_train_player": test_games_with_seen_player,
            "test_games_with_train_player_share": round(test_games_with_seen_player / len(test), 4),
        },
        "distributions": {
            "overall_outcomes": {
                cname: {"count": all_counts[k], "share": round(all_counts[k] / len(cleaned), 5)}
                for k, cname in enumerate(CLASSES)
            },
            "train_outcomes": {
                cname: {"count": train_counts[k], "share": round(train_counts[k] / len(train), 5)}
                for k, cname in enumerate(CLASSES)
            },
            "test_outcomes": evaluation["outcome_distribution"],
            "victory_status_analyzed": dict(win_status_cleaned.most_common()),
            "rating_diff_stats": audit["rated_dedup_summary"]["rating_diff_white_minus_black"],
            "white_rating_stats": audit["rated_dedup_summary"]["white_rating"],
            "black_rating_stats": audit["rated_dedup_summary"]["black_rating"],
            "rating_diff_histogram": compute_histogram(diff_vals, 100, -600, 600),
            "avg_rating_histogram": compute_histogram(avg_rating_vals, 150, 900, 2400),
            "temporal_distribution": temporal_bars,
            "time_controls_top_10": audit["rated_dedup_summary"]["top_12_increment_codes"][:10],
            "estimated_speed_bands": audit["rated_dedup_summary"]["estimated_speed_bands_modern_formula"],
            "equal_rating_games": {
                "n": eq_n,
                "white": eq_w,
                "draw": eq_d,
                "black": eq_b,
                "decisive_white_share": round(eq_w / eq_dec, 4) if eq_dec > 0 else 0.0,
                "mean_white_score": round((eq_w + 0.5 * eq_d) / eq_n, 4) if eq_n > 0 else 0.0,
                "z_stat_vs_50_50_decisive": round(eq_z, 3),
                "two_sided_p_value": round(eq_p, 4),
            },
        },
        "audit_highlights": {
            "column_count": audit["dimensions"]["column_count"],
            "columns": audit["dimensions"]["columns"],
            "total_missing_cells": audit["total_missing_cells"],
            "exact_duplicate_rows": audit["duplicates"]["exact_duplicate_rows"],
            "unique_ids_duplicated": audit["duplicates"]["unique_ids_duplicated"],
            "extra_rows_from_duplicate_ids": audit["duplicates"]["extra_rows_from_duplicate_ids"],
            "conflicting_duplicate_ids_formatting": audit["duplicates"]["conflicting_duplicate_ids_formatting"],
            "conflicting_duplicate_ids_analytical": audit["duplicates"]["conflicting_duplicate_ids_analytical"],
            "scientific_notation_created_at_rows": audit["validation"]["scientific_notation_created_at_rows"],
            "has_variant_column": audit["validation"]["has_variant_column"],
            "has_explicit_speed_column": audit["validation"]["has_explicit_speed_column"],
            "unique_eco_codes": audit["validation"]["unique_eco_codes"],
            "unique_players_dedup": audit["players_dedup"]["unique_players"],
            "mean_games_per_player": audit["players_dedup"]["mean_games_per_player"],
            "median_games_per_player": audit["players_dedup"]["median_games_per_player"],
            "top_10_players": audit["players_dedup"]["top_10_players"],
            "turns_le_1_raw": audit["validation"]["turns_le_1_raw"],
            "turns_le_1_analyzed": sum(1 for r in cleaned if r["turns"] <= 1),
            "timestamp_min_utc": audit["timestamps_dedup"]["min_utc"],
            "timestamp_max_utc": audit["timestamps_dedup"]["max_utc"],
        },
        "model": model,
        "test_evaluation": evaluation["metrics"],
        "predicted_class_distribution": evaluation["predicted_class_distribution"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "calibration_decile_bins": evaluation["calibration_decile_bins"],
        "calibration_fixed_bins": evaluation["calibration_fixed_bins"],
        "rating_band_calibration": evaluation["rating_band_calibration"],
        "probability_curve": build_curve(model["theta_scaled_400"], -800, 800, 25),
        "sensitivity_checks": sensitivity_checks,
    }

    # Save full model + results JSON (pipeline/output/results.json)
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    # Save compact web JSON bundle (src/data/analysis.json)
    web_path = web_data_dir / "analysis.json"
    web_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    # Also save compact metrics CSV for easy inspection
    metrics_csv_path = out_dir / "test_metrics.csv"
    with metrics_csv_path.open("w", encoding="utf-8", newline="") as f:
        mw = csv.writer(f)
        mw.writerow(["metric", "value"])
        for k, v in evaluation["metrics"].items():
            if isinstance(v, dict):
                for sk, sv in v.items():
                    mw.writerow([f"{k}.{sk}", sv])
            else:
                mw.writerow([k, v])

    return results_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multinomial logistic analysis pipeline.")
    parser.add_argument("--input", default=None, help="Path to raw games.csv")
    parser.add_argument("--output-dir", default="pipeline/output", help="Directory for pipeline outputs")
    parser.add_argument("--web-data-dir", default="src/data", help="Directory for compact React JSON bundle")
    args = parser.parse_args()

    try:
        input_path = resolve_input_path(args.input)
        res = run_pipeline(input_path, Path(args.output_dir), Path(args.web_data_dir))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    m = res["test_evaluation"]
    p100 = res["model"]["parameters_per_100_points"]
    print("=== PIPELINE COMPLETE ===")
    print(f"Input: {input_path} (SHA-256: {res['project']['input_sha256'][:16]}...)")
    print(f"Raw rows: {res['sample_flow']['raw_rows']:,}")
    print(f"Analyzed games: {res['sample_flow']['analyzed_games']:,}")
    print(f"Exclusions: {res['sample_flow']['exclusions']}")
    print(f"Train / Test: {res['split']['n_train']:,} / {res['split']['n_test']:,} ({res['split']['actual_train_fraction']*100:.2f}% / {res['split']['actual_test_fraction']*100:.2f}%)")
    print(f"Model converged: {res['model']['converged']} ({res['model']['iterations']} iters, max |g|={res['model']['max_abs_gradient']:.2e})")
    print(f"White vs Black (per 100 pts): intercept={p100['white_intercept']['estimate']:.4f} (p={p100['white_intercept']['p_value']:.4g}), slope={p100['white_slope_100']['estimate']:.4f} (p={p100['white_slope_100']['p_value']:.4g})")
    print(f"Draw  vs Black (per 100 pts): intercept={p100['draw_intercept']['estimate']:.4f} (p={p100['draw_intercept']['p_value']:.4g}), slope={p100['draw_slope_100']['estimate']:.4f} (p={p100['draw_slope_100']['p_value']:.4g})")
    print(f"Train McFadden R²: {res['model']['mcfadden_pseudo_r2']:.5f}, LR χ²={res['model']['likelihood_ratio_chi2']:.2f} (p={res['model']['likelihood_ratio_p_value']:.3e})")
    print(f"Test Accuracy: {m['accuracy']:.4f} (majority baseline: {m['majority_class_accuracy']:.4f})")
    print(f"Test Multiclass Log Loss (nats): {m['log_loss_nat']:.5f} (null: {m['null_log_loss_nat']:.5f})")
    print(f"Test Mean Neg log10 Likelihood: {m['mean_neg_log10_likelihood']:.5f}")
    print(f"Test White-score ECE (decile bins): {m['decile_ece_white_score']:.5f}")
    print(f"Test White-score MACE (decile bins): {m['decile_mace_white_score']:.5f}")
    print(f"Test White-score Brier: {m['white_score_brier_score']:.5f}")
    print(f"Test Multiclass Brier: {m['multiclass_brier_score']:.5f}")
    print(f"Confusion Matrix (actual rows [W,D,B] x pred cols [W,D,B]): {res['confusion_matrix']['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
