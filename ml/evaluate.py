from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_at_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """Compute threshold-dependent classification metrics and confusion matrix."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    y_pred = (p_arr >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    report = classification_report(
        y_arr,
        y_pred,
        labels=[0, 1],
        target_names=["Retained (0)", "Churned (1)"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": report,
    }


def _downsample_curve(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    thresholds: np.ndarray | None = None,
    max_points: int = 200,
) -> dict[str, list[float]]:
    """Downsample curve arrays evenly to keep JSON artifacts compact while preserving endpoints."""
    n = len(x_vals)
    if n <= max_points:
        indices = np.arange(n)
    else:
        indices = np.unique(np.linspace(0, n - 1, max_points, dtype=int))

    result: dict[str, list[float]] = {
        "x": [round(float(x_vals[i]), 5) for i in indices],
        "y": [round(float(y_vals[i]), 5) for i in indices],
    }
    if thresholds is not None and len(thresholds) > 0:
        t_list: list[float] = []
        for i in indices:
            idx = min(int(i), len(thresholds) - 1)
            val = float(thresholds[idx])
            t_list.append(1.0 if np.isinf(val) else round(val, 5))
        result["thresholds"] = t_list
    return result


def evaluate_probabilities(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
    n_cal_bins: int = 10,
) -> dict[str, Any]:
    """Compute full threshold-independent and threshold-dependent evaluation metrics and curves."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)

    threshold_metrics = evaluate_at_threshold(y_arr, p_arr, threshold)
    has_both_classes = len(np.unique(y_arr)) > 1
    roc_auc = round(float(roc_auc_score(y_arr, p_arr)), 4) if has_both_classes else 0.5
    pr_auc = round(float(average_precision_score(y_arr, p_arr)), 4) if has_both_classes else 0.0
    brier = round(float(brier_score_loss(y_arr, p_arr)), 4)

    fpr, tpr, roc_thresh = roc_curve(y_arr, p_arr) if has_both_classes else (np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    prec_curve, rec_curve, pr_thresh = (
        precision_recall_curve(y_arr, p_arr)
        if has_both_classes
        else (np.array([1.0]), np.array([1.0]), np.array([0.5]))
    )
    prob_true, prob_pred = calibration_curve(y_arr, p_arr, n_bins=n_cal_bins, strategy="quantile")

    roc_ds = _downsample_curve(fpr, tpr, roc_thresh)
    pr_ds = _downsample_curve(rec_curve, prec_curve, pr_thresh)

    return {
        **threshold_metrics,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "curves": {
            "roc": {"fpr": roc_ds["x"], "tpr": roc_ds["y"], "thresholds": roc_ds.get("thresholds", [])},
            "pr": {
                "recall": pr_ds["x"],
                "precision": pr_ds["y"],
                "thresholds": pr_ds.get("thresholds", []),
            },
            "calibration": {
                "prob_pred": [round(float(v), 5) for v in prob_pred],
                "prob_true": [round(float(v), 5) for v in prob_true],
            },
        },
    }


def find_optimal_f1_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    min_threshold: float = 0.15,
    max_threshold: float = 0.85,
) -> float:
    """Select the decision threshold maximizing churn-class F1 on OOF training probabilities."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    candidates = np.linspace(min_threshold, max_threshold, 71)
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in candidates:
        preds = (p_arr >= thresh).astype(int)
        score = float(f1_score(y_arr, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 4)


def evaluate_group_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
    group_df: pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    """Compute held-out test metrics across protected demographic groups for fairness checks."""
    results: dict[str, list[dict[str, Any]]] = {}
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)

    for col in group_df.columns:
        group_rows: list[dict[str, Any]] = []
        col_series = group_df[col].reset_index(drop=True)
        for val in sorted(col_series.dropna().unique(), key=str):
            mask = (col_series == val).to_numpy()
            if int(mask.sum()) == 0:
                continue
            y_sub = y_arr[mask]
            p_sub = p_arr[mask]
            y_pred = (p_sub >= threshold).astype(int)
            has_two = len(np.unique(y_sub)) > 1
            group_rows.append(
                {
                    "group_value": str(val),
                    "support": int(mask.sum()),
                    "churn_rate": round(float(y_sub.mean()), 4),
                    "precision": round(float(precision_score(y_sub, y_pred, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_sub, y_pred, zero_division=0)), 4),
                    "f1": round(float(f1_score(y_sub, y_pred, zero_division=0)), 4),
                    "roc_auc": round(float(roc_auc_score(y_sub, p_sub)), 4) if has_two else None,
                    "pr_auc": (
                        round(float(average_precision_score(y_sub, p_sub)), 4) if has_two else None
                    ),
                }
            )
        results[str(col)] = group_rows
    return results
