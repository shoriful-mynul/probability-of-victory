#!/usr/bin/env python3
"""Phase 1 — Secondary Exploratory Model.

Tests whether average player rating adds predictive information beyond signed
rating difference on the exact frozen Phase 0 baseline train/test split:

    Primary (frozen):    Outcome ~ rating_difference
    Secondary (explore): Outcome ~ rating_difference + average_rating

where:
    rating_difference = white_rating - black_rating
    average_rating    = (white_rating + black_rating) / 2

Strict guarantees:
- Does NOT modify or overwrite primary pipeline outputs, baseline_v1, or web JSON.
- Uses the exact same cleaned observations, outcome labels, and train/test IDs
  as artifacts/baseline_v1/outputs/test_predictions.csv.
- Fits standardization parameters strictly on training data only.
- Evaluates both models on the exact same 3,093 held-out test games using
  identical metric definitions.
"""

from __future__ import annotations

import collections
import csv
import datetime as dt
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

CLASSES = ("white", "draw", "black")
CLASS_TO_IDX = {"white": 0, "draw": 1, "black": 2}
RANDOM_SEED = 42

RAW_CLEAN_PATH = Path("pipeline/output/cleaned_games.csv")
BASELINE_MANIFEST_PATH = Path("artifacts/baseline_v1/manifest.json")
BASELINE_PREDS_PATH = Path("artifacts/baseline_v1/outputs/test_predictions.csv")
OUT_PIPELINE_DIR = Path("pipeline/output/secondary_model")
OUT_ARTIFACT_DIR = Path("artifacts/secondary_model")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def softmax3(eta0: float, eta1: float) -> tuple[float, float, float]:
    m = max(eta0, eta1, 0.0)
    e0 = math.exp(eta0 - m)
    e1 = math.exp(eta1 - m)
    e2 = math.exp(-m)
    s = e0 + e1 + e2
    return e0 / s, e1 / s, e2 / s


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise ValueError("Singular matrix encountered in Newton step.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col:
                f = aug[r][col]
                aug[r] = [aug[r][j] - f * aug[col][j] for j in range(n + 1)]
    return [aug[i][n] for i in range(n)]


def invert_matrix(mat: list[list[float]]) -> list[list[float]]:
    n = len(mat)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise ValueError("Singular Hessian encountered during inversion.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col:
                f = aug[r][col]
                aug[r] = [aug[r][j] - f * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def pearson_r(xs: list[float], ys: list[float]) -> float:
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def fit_multinomial_logit_p(
    x_rows: list[list[float]],
    labels: list[int],
    feature_names: list[str],
    max_iter: int = 100,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fit unregularized 3-class multinomial logit with k features (+ intercept).

    Parameter vector theta length = 2 * (1 + k):
        [alpha_W, b_W_1, ..., b_W_k, alpha_D, b_D_1, ..., b_D_k]
    Reference class: black (eta_B = 0).
    """
    n = len(x_rows)
    p = 1 + len(feature_names)
    dim = 2 * p
    counts = [0, 0, 0]
    for y in labels:
        counts[y] += 1

    theta = [0.0] * dim
    theta[0] = math.log(max(counts[0], 1) / max(counts[2], 1))
    theta[p] = math.log(max(counts[1], 1) / max(counts[2], 1))

    design = [[1.0] + row for row in x_rows]

    def nll_grad_hess(th: list[float]) -> tuple[float, list[float], list[list[float]]]:
        nll = 0.0
        g = [0.0] * dim
        h = [[0.0] * dim for _ in range(dim)]
        for xi, y in zip(design, labels):
            eta0 = sum(th[j] * xi[j] for j in range(p))
            eta1 = sum(th[p + j] * xi[j] for j in range(p))
            p0, p1, p2 = softmax3(eta0, eta1)
            py = p0 if y == 0 else (p1 if y == 1 else p2)
            nll -= math.log(max(py, 1e-300))

            r0 = p0 - (1.0 if y == 0 else 0.0)
            r1 = p1 - (1.0 if y == 1 else 0.0)
            for j in range(p):
                g[j] += r0 * xi[j]
                g[p + j] += r1 * xi[j]

            w00 = p0 * (1.0 - p0)
            w11 = p1 * (1.0 - p1)
            w01 = -p0 * p1
            for j in range(p):
                xj = xi[j]
                for k in range(j, p):
                    xjk = xj * xi[k]
                    h[j][k] += w00 * xjk
                    h[p + j][p + k] += w11 * xjk
                for k in range(p):
                    h[j][p + k] += w01 * xj * xi[k]

        for j in range(p):
            for k in range(j + 1, p):
                h[k][j] = h[j][k]
                h[p + k][p + j] = h[p + j][p + k]
            for k in range(p):
                h[p + k][j] = h[j][p + k]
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

        step = solve_linear_system(hess, [-v for v in grad])
        slope = sum(g * s for g, s in zip(grad, step))
        step_norm = max(abs(s) for s in step)
        alpha = 1.0
        accepted = False
        while alpha > 1e-12:
            cand = [theta[j] + alpha * step[j] for j in range(dim)]
            cand_nll, cand_grad, _ = nll_grad_hess(cand)
            cand_gnorm = max(abs(v) for v in cand_grad)
            if cand_nll <= nll + 1e-4 * alpha * slope or cand_gnorm < grad_norm:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted or step_norm < 1e-11:
            break

    nll, grad, hess = nll_grad_hess(theta)
    grad_norm = max(abs(v) for v in grad)
    rel_grad_norm = grad_norm / max(n, 1)
    converged = grad_norm < tol or rel_grad_norm < 1e-10
    cov = invert_matrix(hess)
    ses = [math.sqrt(max(cov[i][i], 0.0)) for i in range(dim)]

    nll_null = -sum(c * math.log(c / n) for c in counts if c > 0)
    lr_stat = 2.0 * (nll_null - nll)
    mcfadden_r2 = 1.0 - (nll / nll_null) if nll_null > 0 else 0.0

    names = ["intercept"] + feature_names
    params_std: dict[str, Any] = {}
    for cls_prefix, offset in (("white", 0), ("draw", p)):
        for j, fname in enumerate(names):
            est = theta[offset + j]
            se = ses[offset + j]
            z = est / se if se > 0 else 0.0
            params_std[f"{cls_prefix}_{fname}"] = {
                "estimate": round(est, 6),
                "std_error": round(se, 6),
                "z_stat": round(z, 4),
                "p_value": two_sided_p(z),
                "ci95_low": round(est - 1.959963984540054 * se, 6),
                "ci95_high": round(est + 1.959963984540054 * se, 6),
            }

    return {
        "converged": converged,
        "iterations": iters,
        "max_abs_gradient": grad_norm,
        "relative_max_gradient": rel_grad_norm,
        "num_parameters": dim,
        "reference_class": "black",
        "train_log_likelihood": -nll,
        "train_null_log_likelihood": -nll_null,
        "train_log_loss_nat": nll / n,
        "train_mcfadden_pseudo_r2": mcfadden_r2,
        "train_lr_chi2_vs_null": lr_stat,
        "train_aic": 2.0 * dim + 2.0 * nll,
        "train_bic": dim * math.log(n) + 2.0 * nll,
        "theta_standardized": theta,
        "cov_standardized": cov,
        "parameters_standardized": params_std,
    }


def evaluate_preds(preds: list[dict[str, Any]], train_priors: dict[str, float]) -> dict[str, Any]:
    """Compute exact uniform evaluation metrics from standardized prediction dicts."""
    n = len(preds)
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    pred_counts = {c: 0 for c in CLASSES}
    actual_counts = {c: 0 for c in CLASSES}

    ll_sum = 0.0
    ll10_sum = 0.0
    null_ll_sum = 0.0
    brier_mc_sum = 0.0
    brier_ws_sum = 0.0
    correct = 0

    for p in preds:
        y_name = p["actual"]
        yh_name = p["predicted"]
        y = CLASS_TO_IDX[y_name]
        yh = CLASS_TO_IDX[yh_name]
        cm[y][yh] += 1
        pred_counts[yh_name] += 1
        actual_counts[y_name] += 1
        if y == yh:
            correct += 1

        probs = {"white": p["p_white"], "draw": p["p_draw"], "black": p["p_black"]}
        py = max(probs[y_name], 1e-15)
        ll_sum -= math.log(py)
        ll10_sum -= math.log10(py)
        null_ll_sum -= math.log(max(train_priors[y_name], 1e-15))

        for c in CLASSES:
            brier_mc_sum += (probs[c] - (1.0 if y_name == c else 0.0)) ** 2

        ws_pred = p["expected_white_score"]
        brier_ws_sum += (ws_pred - p["actual_score"]) ** 2

    # Per-class P / R / F1
    per_class: dict[str, Any] = {}
    f1s, recs = [], []
    for k, c in enumerate(CLASSES):
        tp = cm[k][k]
        fp = sum(cm[r][k] for r in range(3)) - tp
        fn = sum(cm[k][col] for col in range(3)) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "support": actual_counts[c],
            "predicted": pred_counts[c],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 5),
            "recall": round(rec, 5),
            "f1": round(f1, 5),
        }
        f1s.append(f1)
        recs.append(rec)

    macro_f1 = sum(f1s) / 3.0
    weighted_f1 = sum(f1s[k] * actual_counts[CLASSES[k]] for k in range(3)) / n
    balanced_acc = sum(recs) / 3.0

    # White expected-score calibration: 10 equal-frequency deciles (matches baseline_v1 sort order)
    sorted_p = sorted(preds, key=lambda x: (x["expected_white_score"], x["rating_diff"]))
    decile_bins = []
    ece_w = 0.0
    mace_u = 0.0
    for b in range(10):
        lo = (b * n) // 10
        hi = ((b + 1) * n) // 10
        ch = sorted_p[lo:hi]
        cnt = len(ch)
        mp = sum(x["expected_white_score"] for x in ch) / cnt
        ma = sum(x["actual_score"] for x in ch) / cnt
        gap = ma - mp
        ece_w += abs(gap) * cnt
        mace_u += abs(gap)
        var_a = statistics.variance([x["actual_score"] for x in ch]) if cnt > 1 else 0.0
        se_a = math.sqrt(var_a / cnt)
        decile_bins.append({
            "bin": b + 1,
            "n": cnt,
            "mean_predicted_score": round(mp, 5),
            "mean_actual_score": round(ma, 5),
            "residual_actual_minus_pred": round(gap, 5),
            "abs_gap": round(abs(gap), 5),
            "actual_se": round(se_a, 5),
        })

    # Per-class one-vs-rest decile ECE
    class_decile_ece = {}
    for c in CLASSES:
        key = f"p_{c}"
        sp = sorted(preds, key=lambda x: (x[key], x["id"]))
        w_abs = 0.0
        for b in range(10):
            lo = (b * n) // 10
            hi = ((b + 1) * n) // 10
            ch = sp[lo:hi]
            mp = sum(x[key] for x in ch) / len(ch)
            ma = sum(1.0 if x["actual"] == c else 0.0 for x in ch) / len(ch)
            w_abs += abs(ma - mp) * len(ch)
        class_decile_ece[c] = round(w_abs / n, 5)

    p_draws = sorted(x["p_draw"] for x in preds)
    mean_pred_ws = sum(x["expected_white_score"] for x in preds) / n
    mean_act_ws = sum(x["actual_score"] for x in preds) / n

    return {
        "metrics": {
            "n_test": n,
            "accuracy": round(correct / n, 5),
            "multiclass_log_loss_nat": round(ll_sum / n, 5),
            "null_log_loss_nat": round(null_ll_sum / n, 5),
            "mean_neg_log10_likelihood": round(ll10_sum / n, 5),
            "test_mcfadden_pseudo_r2": round(1.0 - (ll_sum / null_ll_sum), 5),
            "multiclass_brier_score": round(brier_mc_sum / n, 5),
            "white_score_brier_score": round(brier_ws_sum / n, 5),
            "macro_f1": round(macro_f1, 5),
            "weighted_f1": round(weighted_f1, 5),
            "balanced_accuracy": round(balanced_acc, 5),
            "expected_white_score_mean": round(mean_pred_ws, 5),
            "actual_white_score_mean": round(mean_act_ws, 5),
            "overall_score_bias_actual_minus_pred": round(mean_act_ws - mean_pred_ws, 5),
            "decile_ece_white_score": round(ece_w / n, 5),
            "decile_mace_white_score": round(mace_u / 10.0, 5),
            "class_decile_ece": class_decile_ece,
            "draw_predictions": pred_counts["draw"],
            "p_draw_min": round(p_draws[0], 5),
            "p_draw_median": round(p_draws[n // 2], 5),
            "p_draw_mean": round(statistics.mean(p_draws), 5),
            "p_draw_max": round(p_draws[-1], 5),
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(CLASSES),
            "rows_meaning": "actual",
            "cols_meaning": "predicted",
            "counts": cm,
        },
        "predicted_class_distribution": {
            c: {"count": pred_counts[c], "share": round(pred_counts[c] / n, 5)}
            for c in CLASSES
        },
        "actual_class_distribution": {
            c: {"count": actual_counts[c], "share": round(actual_counts[c] / n, 5)}
            for c in CLASSES
        },
        "calibration_decile_bins": decile_bins,
    }


def main() -> int:
    # 1. Verify frozen baseline cleaned dataset hash before reading
    manifest = json.loads(BASELINE_MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_clean_sha = manifest["dataset_reference"]["cleaned_dataset"]["sha256"]
    actual_clean_sha = sha256_file(RAW_CLEAN_PATH)
    if actual_clean_sha != expected_clean_sha:
        raise RuntimeError(
            f"cleaned_games.csv SHA-256 mismatch! Expected {expected_clean_sha}, got {actual_clean_sha}"
        )

    # 2. Load cleaned dataset and frozen baseline test IDs / primary predictions
    with RAW_CLEAN_PATH.open("r", encoding="utf-8", newline="") as f:
        clean_rows = list(csv.DictReader(f))
    with BASELINE_PREDS_PATH.open("r", encoding="utf-8", newline="") as f:
        primary_pred_rows = list(csv.DictReader(f))

    primary_test_ids = {r["id"] for r in primary_pred_rows}
    if len(clean_rows) != 15466 or len(primary_test_ids) != 3093:
        raise RuntimeError("Unexpected row counts relative to frozen baseline_v1!")

    # Verify zero missing required feature fields
    missing_features = 0
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for r in clean_rows:
        try:
            wr = float(r["white_rating"])
            br = float(r["black_rating"])
            rd = wr - br
            avg = (wr + br) / 2.0
            if not (math.isfinite(rd) and math.isfinite(avg)):
                missing_features += 1
                continue
        except Exception:
            missing_features += 1
            continue

        rec = {
            "id": r["id"],
            "created_at_ms": float(r["created_at_ms"]),
            "winner": r["winner"],
            "white_score": float(r["white_score"]),
            "rating_diff": rd,
            "average_rating": avg,
        }
        if r["id"] in primary_test_ids:
            test_rows.append(rec)
        else:
            train_rows.append(rec)

    if missing_features > 0:
        raise RuntimeError(f"Found {missing_features} rows with missing/invalid features!")

    # Strict split verification against baseline_v1
    assert len(train_rows) == 12373
    assert len(test_rows) == 3093
    assert {r["id"] for r in test_rows} == primary_test_ids
    assert max(r["created_at_ms"] for r in train_rows) < min(r["created_at_ms"] for r in test_rows)

    # Sort deterministically by (created_at_ms, id)
    train_rows.sort(key=lambda r: (r["created_at_ms"], r["id"]))
    test_rows.sort(key=lambda r: (r["created_at_ms"], r["id"]))

    # 3. Inspect feature scales & Pearson correlation on TRAINING DATA ONLY
    tr_d = [r["rating_diff"] for r in train_rows]
    tr_a = [r["average_rating"] for r in train_rows]
    mean_d = statistics.mean(tr_d)
    sd_d = statistics.stdev(tr_d)
    mean_a = statistics.mean(tr_a)
    sd_a = statistics.stdev(tr_a)
    corr_tr = pearson_r(tr_d, tr_a)

    # Standardize using TRAINING PARAMETERS ONLY
    x_train = [[(r["rating_diff"] - mean_d) / sd_d, (r["average_rating"] - mean_a) / sd_a] for r in train_rows]
    x_test = [[(r["rating_diff"] - mean_d) / sd_d, (r["average_rating"] - mean_a) / sd_a] for r in test_rows]
    y_train = [CLASS_TO_IDX[r["winner"]] for r in train_rows]

    # Refit primary formula in memory strictly for exact nested LR test check (never overwrites baseline)
    x_train_pri = [[(r["rating_diff"] - mean_d) / sd_d] for r in train_rows]
    pri_fit_check = fit_multinomial_logit_p(x_train_pri, y_train, ["rating_diff_z"])

    # 4. Fit secondary exploratory model
    sec_fit = fit_multinomial_logit_p(
        x_train, y_train, ["rating_diff_z", "average_rating_z"]
    )
    if not sec_fit["converged"]:
        raise RuntimeError(f"Secondary model did not converge (grad={sec_fit['max_abs_gradient']})")

    # Convert standardized slopes back to interpretable per-100-rating-point units
    th = sec_fit["theta_standardized"]
    cov = sec_fit["cov_standardized"]
    def raw_per_100(idx: int, sd_val: float, name: str) -> dict[str, Any]:
        scale = 100.0 / sd_val
        est = th[idx] * scale
        se = math.sqrt(max(cov[idx][idx], 0.0)) * scale
        z = est / se if se > 0 else 0.0
        return {
            "name": name,
            "estimate": round(est, 6),
            "std_error": round(se, 6),
            "z_stat": round(z, 4),
            "p_value": two_sided_p(z),
            "ci95_low": round(est - 1.959963984540054 * se, 6),
            "ci95_high": round(est + 1.959963984540054 * se, 6),
            "odds_ratio_per_100": round(math.exp(est), 4),
        }

    # Intercept at rating_diff = 0, average_rating = mean_a (training mean)
    params_raw_100 = {
        "white_slope_diff_per_100": raw_per_100(1, sd_d, "white_slope_diff_per_100"),
        "white_slope_avg_per_100": raw_per_100(2, sd_a, "white_slope_avg_per_100"),
        "draw_slope_diff_per_100": raw_per_100(4, sd_d, "draw_slope_diff_per_100"),
        "draw_slope_avg_per_100": raw_per_100(5, sd_a, "draw_slope_avg_per_100"),
    }

    # Nested Likelihood Ratio test on training data (Secondary vs Primary, df = 2)
    lr_diff_stat = 2.0 * (sec_fit["train_log_likelihood"] - pri_fit_check["train_log_likelihood"])
    lr_diff_p = math.exp(-max(lr_diff_stat, 0.0) / 2.0)  # exact chi-square df=2 survival fn

    # 5. Predict on held-out test set (exact same IDs & order)
    tr_counts = collections.Counter(r["winner"] for r in train_rows)
    tr_priors = {c: tr_counts[c] / len(train_rows) for c in CLASSES}

    sec_preds: list[dict[str, Any]] = []
    for r, x in zip(test_rows, x_test):
        etaW = th[0] + th[1] * x[0] + th[2] * x[1]
        etaD = th[3] + th[4] * x[0] + th[5] * x[1]
        pw, pd, pb = softmax3(etaW, etaD)
        probs = (pw, pd, pb)
        yhat = CLASSES[max(range(3), key=lambda k: probs[k])]
        sec_preds.append({
            "id": r["id"],
            "created_at_ms": r["created_at_ms"],
            "rating_diff": r["rating_diff"],
            "average_rating": r["average_rating"],
            "actual": r["winner"],
            "actual_score": r["white_score"],
            "predicted": yhat,
            "p_white": pw,
            "p_draw": pd,
            "p_black": pb,
            "expected_white_score": pw + 0.5 * pd,
        })

    # Load frozen primary test predictions for exact paired evaluation
    pri_preds_by_id = {
        r["id"]: {
            "id": r["id"],
            "created_at_ms": float(r["created_at_ms"]),
            "rating_diff": float(r["rating_diff"]),
            "actual": r["actual"],
            "actual_score": float(r["actual_score"]),
            "predicted": r["predicted"],
            "p_white": float(r["p_white"]),
            "p_draw": float(r["p_draw"]),
            "p_black": float(r["p_black"]),
            "expected_white_score": float(r["expected_white_score"]),
        }
        for r in primary_pred_rows
    }
    pri_preds = [pri_preds_by_id[r["id"]] for r in sec_preds]
    assert all(a["id"] == b["id"] and a["actual"] == b["actual"] for a, b in zip(pri_preds, sec_preds))

    pri_eval = evaluate_preds(pri_preds, tr_priors)
    sec_eval = evaluate_preds(sec_preds, tr_priors)

    # Paired per-game test log-loss difference (secondary - primary; negative = secondary better)
    ll_diffs = [
        (-math.log(max(s[f"p_{s['actual']}"], 1e-15))) - (-math.log(max(p[f"p_{p['actual']}"], 1e-15)))
        for p, s in zip(pri_preds, sec_preds)
    ]
    mean_ll_diff = statistics.mean(ll_diffs)
    se_ll_diff = statistics.stdev(ll_diffs) / math.sqrt(len(ll_diffs))
    z_ll_diff = mean_ll_diff / se_ll_diff if se_ll_diff > 0 else 0.0
    p_ll_diff = two_sided_p(z_ll_diff)

    # Build explicit comparison table with sign conventions
    METRIC_SPECS = [
        ("accuracy", "higher_is_better"),
        ("multiclass_log_loss_nat", "lower_is_better"),
        ("mean_neg_log10_likelihood", "lower_is_better"),
        ("test_mcfadden_pseudo_r2", "higher_is_better"),
        ("multiclass_brier_score", "lower_is_better"),
        ("white_score_brier_score", "lower_is_better"),
        ("macro_f1", "higher_is_better"),
        ("weighted_f1", "higher_is_better"),
        ("balanced_accuracy", "higher_is_better"),
        ("decile_ece_white_score", "lower_is_better"),
        ("decile_mace_white_score", "lower_is_better"),
        ("draw_predictions", "diagnostic_only"),
    ]
    comparison = []
    for mkey, direction in METRIC_SPECS:
        pv = pri_eval["metrics"][mkey]
        sv = sec_eval["metrics"][mkey]
        diff = round(sv - pv, 5)
        if direction == "higher_is_better":
            better = "secondary" if diff > 0 else ("primary" if diff < 0 else "tie")
        elif direction == "lower_is_better":
            better = "secondary" if diff < 0 else ("primary" if diff > 0 else "tie")
        else:
            better = "n/a"
        comparison.append({
            "metric": mkey,
            "primary": pv,
            "secondary": sv,
            "diff_secondary_minus_primary": diff,
            "direction_convention": direction,
            "better_model": better,
        })

    # Write separate outputs (both pipeline/output/secondary_model and artifacts/secondary_model)
    OUT_PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    config_obj = {
        "experiment_id": "secondary_exploratory_avg_rating_v1",
        "label": "exploratory",
        "baseline_reference": "artifacts/baseline_v1/manifest.json",
        "cleaned_dataset_sha256": actual_clean_sha,
        "random_seed": RANDOM_SEED,
        "formula_primary": "Outcome ~ rating_difference",
        "formula_secondary": "Outcome ~ rating_difference + average_rating",
        "feature_definitions": {
            "rating_difference": "white_rating - black_rating",
            "average_rating": "(white_rating + black_rating) / 2",
        },
        "standardization_train_only": {
            "rating_diff_mean": round(mean_d, 6),
            "rating_diff_std": round(sd_d, 6),
            "average_rating_mean": round(mean_a, 6),
            "average_rating_std": round(sd_a, 6),
            "pearson_r_train": round(corr_tr, 6),
        },
        "optimizer": "damped_newton_raphson_armijo_line_search",
        "regularization": "none_unregularized_mle",
        "reference_class": "black",
        "train_n": len(train_rows),
        "test_n": len(test_rows),
        "exact_split_ids_verified_vs_baseline_v1": True,
        "missing_features_count": missing_features,
    }

    results_obj = {
        "experiment_id": config_obj["experiment_id"],
        "label": "exploratory",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": config_obj,
        "convergence": {
            "converged": sec_fit["converged"],
            "iterations": sec_fit["iterations"],
            "max_abs_gradient": sec_fit["max_abs_gradient"],
            "relative_max_gradient": sec_fit["relative_max_gradient"],
        },
        "training_fit": {
            "secondary_log_likelihood": round(sec_fit["train_log_likelihood"], 5),
            "primary_log_likelihood_refit_check": round(pri_fit_check["train_log_likelihood"], 5),
            "secondary_train_log_loss_nat": round(sec_fit["train_log_loss_nat"], 5),
            "secondary_train_mcfadden_r2": round(sec_fit["train_mcfadden_pseudo_r2"], 5),
            "secondary_train_aic": round(sec_fit["train_aic"], 2),
            "primary_train_aic": round(pri_fit_check["train_aic"], 2),
            "secondary_train_bic": round(sec_fit["train_bic"], 2),
            "primary_train_bic": round(pri_fit_check["train_bic"], 2),
            "nested_lr_chi2_vs_primary": round(lr_diff_stat, 4),
            "nested_lr_df": 2,
            "nested_lr_p_value": lr_diff_p,
        },
        "parameters_standardized": sec_fit["parameters_standardized"],
        "parameters_raw_per_100_points": params_raw_100,
        "primary_test_evaluation_recomputed": pri_eval,
        "secondary_test_evaluation": sec_eval,
        "paired_comparison": comparison,
        "paired_test_log_loss_diff": {
            "mean_secondary_minus_primary": round(mean_ll_diff, 6),
            "se": round(se_ll_diff, 6),
            "z_stat": round(z_ll_diff, 4),
            "two_sided_p_value": round(p_ll_diff, 5),
            "sign_convention": "negative means secondary has lower (better) test log loss",
            "caveat": "Paired test assumes independent games; 65.8% train/test player overlap makes SE optimistic.",
        },
    }

    # Save deterministic JSONs (exclude timestamp in reproducible_core for byte-for-byte check!)
    repro_core = {k: v for k, v in results_obj.items() if k != "generated_at_utc"}
    for out_dir in (OUT_PIPELINE_DIR, OUT_ARTIFACT_DIR):
        (out_dir / "config.json").write_text(json.dumps(config_obj, indent=2), encoding="utf-8")
        (out_dir / "results.json").write_text(json.dumps(results_obj, indent=2), encoding="utf-8")
        (out_dir / "results_deterministic.json").write_text(json.dumps(repro_core, indent=2), encoding="utf-8")
        # Comparison CSV
        with (out_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
            cw = csv.DictWriter(
                f,
                fieldnames=[
                    "metric",
                    "primary",
                    "secondary",
                    "diff_secondary_minus_primary",
                    "direction_convention",
                    "better_model",
                ],
            )
            cw.writeheader()
            cw.writerows(comparison)

    # Save full test predictions CSV to pipeline/output/secondary_model/
    with (OUT_PIPELINE_DIR / "test_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        pw = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "created_at_ms",
                "rating_diff",
                "average_rating",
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
        for row in sec_preds:
            pw.writerow({
                **row,
                "p_white": f"{row['p_white']:.6f}",
                "p_draw": f"{row['p_draw']:.6f}",
                "p_black": f"{row['p_black']:.6f}",
                "expected_white_score": f"{row['expected_white_score']:.6f}",
            })

    # Also save test metrics flat CSV to both dirs
    for out_dir in (OUT_PIPELINE_DIR, OUT_ARTIFACT_DIR):
        with (out_dir / "test_metrics.csv").open("w", encoding="utf-8", newline="") as f:
            mw = csv.writer(f)
            mw.writerow(["metric", "value"])
            for k, v in sec_eval["metrics"].items():
                if isinstance(v, dict):
                    for sk, sv in v.items():
                        mw.writerow([f"{k}.{sk}", sv])
                else:
                    mw.writerow([k, v])

    # Print summary
    det_sha = sha256_file(OUT_ARTIFACT_DIR / "results_deterministic.json")
    preds_sha = sha256_file(OUT_PIPELINE_DIR / "test_predictions.csv")
    print("=== SECONDARY EXPLORATORY MODEL COMPLETE ===")
    print(f"Split verified: train={len(train_rows):,}, test={len(test_rows):,}, exact match vs baseline_v1=True")
    print(f"Train feature correlation r(rating_diff, average_rating) = {corr_tr:.5f}")
    print(f"Train scaling: diff mean={mean_d:.2f} sd={sd_d:.2f} | avg mean={mean_a:.2f} sd={sd_a:.2f}")
    print(f"Converged: {sec_fit['converged']} ({sec_fit['iterations']} iters, max |g|={sec_fit['max_abs_gradient']:.2e})")
    print(f"Nested LR test (train, df=2): χ²={lr_diff_stat:.4f}, p={lr_diff_p:.3e}")
    print(f"AIC: primary={pri_fit_check['train_aic']:.2f} -> secondary={sec_fit['train_aic']:.2f} (Δ={sec_fit['train_aic']-pri_fit_check['train_aic']:+.2f})")
    print(f"BIC: primary={pri_fit_check['train_bic']:.2f} -> secondary={sec_fit['train_bic']:.2f} (Δ={sec_fit['train_bic']-pri_fit_check['train_bic']:+.2f})")
    print("Raw slopes (per +100 pts):")
    for k, v in params_raw_100.items():
        print(f"  {k}: {v['estimate']:+.5f} (SE={v['std_error']:.5f}, z={v['z_stat']:+.2f}, p={v['p_value']:.4g}, OR={v['odds_ratio_per_100']:.4f})")
    print("\nPaired test comparison (secondary - primary):")
    for row in comparison:
        print(f"  {row['metric']:28s}: pri={row['primary']:>8} | sec={row['secondary']:>8} | Δ={row['diff_secondary_minus_primary']:>+8} | {row['better_model']} ({row['direction_convention']})")
    print(f"\nPaired test log-loss diff: {mean_ll_diff:+.6f} (SE={se_ll_diff:.6f}, z={z_ll_diff:+.3f}, p={p_ll_diff:.5f})")
    print(f"Secondary CM: {sec_eval['confusion_matrix']['counts']}")
    print(f"Secondary per-class: {json.dumps(sec_eval['per_class'])}")
    print(f"Secondary p_draw range: [{sec_eval['metrics']['p_draw_min']:.5f}, {sec_eval['metrics']['p_draw_max']:.5f}], mean={sec_eval['metrics']['p_draw_mean']:.5f}")
    print(f"Deterministic results SHA-256: {det_sha}")
    print(f"Predictions CSV SHA-256:       {preds_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
