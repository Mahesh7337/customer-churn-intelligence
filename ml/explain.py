from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.special import expit

from ml.features import (
    DEFAULT_ENGINEERED_CATEGORICAL,
    DEFAULT_ENGINEERED_NUMERIC,
    DEFAULT_RAW_CATEGORICAL,
    DEFAULT_RAW_NUMERIC,
    normalize_to_canonical_df,
)
from ml.preprocess import get_transformed_feature_names

SHAP_DISCLAIMER = "These describe the model's behaviour, not proven causes of churn."

EXPLAINER_BY_ALGORITHM = {
    "logistic_regression": ("LinearExplainer", "log-odds"),
    "random_forest": ("TreeExplainer", "probability"),
    "xgboost": ("TreeExplainer", "log-odds"),
    "lightgbm": ("TreeExplainer", "log-odds"),
}

FEATURE_LABELS: dict[str, str] = {
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "addon_count": "Active add-on count (engineered)",
    "avg_monthly_spend": "Average monthly spend (engineered)",
    "charges_per_service": "Charges per service (engineered)",
    "contract_months": "Contract length in months (engineered)",
    "has_internet": "Has internet indicator (engineered)",
    "has_phone": "Has phone indicator (engineered)",
    "is_month_to_month": "Month-to-month indicator (engineered)",
    "is_auto_pay": "Automatic payment indicator (engineered)",
    "is_electronic_check": "Electronic check indicator (engineered)",
    "is_paperless": "Paperless billing indicator (engineered)",
    "has_partner_or_dependents": "Household partner/dependents indicator (engineered)",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract type",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "tenure_group": "Tenure cohort (engineered)",
}

ALL_RAW_AND_ENGINEERED = (
    DEFAULT_RAW_NUMERIC
    + DEFAULT_ENGINEERED_NUMERIC
    + DEFAULT_RAW_CATEGORICAL
    + DEFAULT_ENGINEERED_CATEGORICAL
)


def map_transformed_to_original_feature(transformed_name: str) -> str:
    """Map a ColumnTransformer feature name back to its original or engineered feature."""
    if transformed_name.startswith("num__"):
        return transformed_name[len("num__") :]
    if transformed_name.startswith("cat__"):
        remainder = transformed_name[len("cat__") :]
        for cat_col in sorted(
            DEFAULT_RAW_CATEGORICAL + DEFAULT_ENGINEERED_CATEGORICAL,
            key=len,
            reverse=True,
        ):
            if remainder == cat_col or remainder.startswith(f"{cat_col}_"):
                return cat_col
        return remainder.split("_", 1)[0]
    return transformed_name


def _extract_positive_class_shap(
    raw_shap_values: Any,
    expected_value: Any,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP outputs across linear, XGBoost, LightGBM, and 3D/list Random Forest outputs."""
    if isinstance(raw_shap_values, list):
        sv = np.asarray(raw_shap_values[1] if len(raw_shap_values) > 1 else raw_shap_values[0], dtype=float)
    else:
        arr = np.asarray(raw_shap_values, dtype=float)
        if arr.ndim == 3:
            sv = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        else:
            sv = arr

    ev_arr = np.asarray(expected_value, dtype=float).ravel()
    base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    return sv, base_val


def build_shap_explainer(
    base_pipeline: Any,
    algorithm: str,
    background_df: pd.DataFrame,
) -> tuple[Any, str, str]:
    """Instantiate the appropriate SHAP explainer on the uncalibrated preprocessing+classifier pipeline."""
    prep = base_pipeline.named_steps["preprocess"]
    clf = base_pipeline.named_steps["classifier"]
    X_bg = prep.transform(normalize_to_canonical_df(background_df))

    explainer_name, output_space = EXPLAINER_BY_ALGORITHM.get(
        algorithm, ("TreeExplainer", "log-odds")
    )
    if explainer_name == "LinearExplainer":
        explainer = shap.LinearExplainer(clf, X_bg)
    else:
        explainer = shap.TreeExplainer(clf)
    return explainer, explainer_name, output_space


def _build_plain_sentence(
    label: str,
    feature_val: Any,
    shap_val: float,
    output_space: str,
) -> str:
    direction = "increases" if shap_val > 0 else "decreases"
    unit = "log-odds" if output_space == "log-odds" else "probability"
    val_str = "missing" if feature_val is None or pd.isna(feature_val) else str(feature_val)
    return f"{label} ({val_str}) {direction} churn score ({shap_val:+.3f} {unit})."


def explain_single_row(
    *,
    base_pipeline: Any,
    algorithm: str,
    row_df: pd.DataFrame,
    background_df: pd.DataFrame,
    precomputed_explainer: tuple[Any, str, str] | None = None,
) -> dict[str, Any]:
    """Compute local SHAP attributions for one customer row grouped back to original features."""
    prep = base_pipeline.named_steps["preprocess"]
    clf = base_pipeline.named_steps["classifier"]
    canonical_row = normalize_to_canonical_df(row_df)

    # Extract engineered feature values alongside raw values for readable display
    eng_df = prep.named_steps["feature_engineer"].transform(canonical_row)
    X_t = prep.transform(canonical_row)
    transformed_names = get_transformed_feature_names(prep)

    if precomputed_explainer is not None:
        explainer, explainer_name, output_space = precomputed_explainer
    else:
        explainer, explainer_name, output_space = build_shap_explainer(
            base_pipeline=base_pipeline,
            algorithm=algorithm,
            background_df=background_df,
        )
    raw_sv = explainer.shap_values(X_t)
    sv_2d, base_value = _extract_positive_class_shap(raw_sv, explainer.expected_value)
    sv_row = sv_2d[0]

    # Sum transformed SHAP contributions back to original/engineered feature groups
    grouped_shap: dict[str, float] = {}
    for t_name, val in zip(transformed_names, sv_row):
        orig = map_transformed_to_original_feature(t_name)
        grouped_shap[orig] = grouped_shap.get(orig, 0.0) + float(val)

    contributions: list[dict[str, Any]] = []
    for feat, shap_val in grouped_shap.items():
        raw_val = eng_df.iloc[0][feat] if feat in eng_df.columns else None
        if isinstance(raw_val, (np.integer,)):
            display_val: Any = int(raw_val)
        elif isinstance(raw_val, (np.floating,)):
            display_val = round(float(raw_val), 2) if not np.isnan(raw_val) else None
        else:
            display_val = raw_val

        label = FEATURE_LABELS.get(feat, feat)
        contributions.append(
            {
                "feature": feat,
                "label": label,
                "value": display_val,
                "shap_value": round(float(shap_val), 5),
                "direction": "increases_risk" if shap_val >= 0 else "decreases_risk",
                "sentence": _build_plain_sentence(label, display_val, shap_val, output_space),
            }
        )

    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    top_increasing = [c for c in contributions if c["shap_value"] > 0][:5]
    top_decreasing = [c for c in contributions if c["shap_value"] < 0][:5]
    plain_language = [c["sentence"] for c in contributions[:6]]

    uncalibrated_prob = float(clf.predict_proba(X_t)[0, 1])
    raw_model_output = float(base_value + float(np.sum(sv_row)))
    if output_space == "log-odds":
        reconstructed_prob = float(expit(raw_model_output))
    else:
        reconstructed_prob = raw_model_output

    return {
        "explainer_type": explainer_name,
        "output_space": output_space,
        "base_value": round(base_value, 5),
        "raw_model_output": round(raw_model_output, 5),
        "uncalibrated_probability": round(uncalibrated_prob, 5),
        "reconstructed_probability": round(float(min(max(reconstructed_prob, 0.0), 1.0)), 5),
        "contributions": contributions,
        "top_increasing": top_increasing,
        "top_decreasing": top_decreasing,
        "plain_language_factors": plain_language,
        "disclaimer": SHAP_DISCLAIMER,
    }


def compute_global_shap_summary(
    *,
    base_pipeline: Any,
    algorithm: str,
    sample_df: pd.DataFrame,
    background_df: pd.DataFrame,
    top_k_dependence: int = 10,
) -> dict[str, Any]:
    """Compute global feature importance, beeswarm points, and dependence data on a real sample."""
    prep = base_pipeline.named_steps["preprocess"]
    canonical_sample = normalize_to_canonical_df(sample_df)
    eng_df = prep.named_steps["feature_engineer"].transform(canonical_sample)
    X_t = prep.transform(canonical_sample)
    transformed_names = get_transformed_feature_names(prep)

    explainer, explainer_name, output_space = build_shap_explainer(
        base_pipeline=base_pipeline,
        algorithm=algorithm,
        background_df=background_df,
    )
    raw_sv = explainer.shap_values(X_t)
    sv_2d, base_value = _extract_positive_class_shap(raw_sv, explainer.expected_value)

    # Group transformed matrix columns -> original/engineered feature matrix (n_samples, n_orig_features)
    orig_order: list[str] = []
    col_indices_by_orig: dict[str, list[int]] = {}
    for idx, t_name in enumerate(transformed_names):
        orig = map_transformed_to_original_feature(t_name)
        if orig not in col_indices_by_orig:
            orig_order.append(orig)
            col_indices_by_orig[orig] = []
        col_indices_by_orig[orig].append(idx)

    grouped_matrix = np.zeros((sv_2d.shape[0], len(orig_order)), dtype=float)
    for j, orig in enumerate(orig_order):
        grouped_matrix[:, j] = sv_2d[:, col_indices_by_orig[orig]].sum(axis=1)

    importance_rows: list[dict[str, Any]] = []
    for j, orig in enumerate(orig_order):
        vals = grouped_matrix[:, j]
        pos_vals = vals[vals > 0]
        neg_vals = vals[vals < 0]
        importance_rows.append(
            {
                "feature": orig,
                "label": FEATURE_LABELS.get(orig, orig),
                "mean_abs_shap": round(float(np.mean(np.abs(vals))), 5),
                "mean_shap": round(float(np.mean(vals)), 5),
                "std_shap": round(float(np.std(vals)), 5),
                "mean_positive_impact": round(float(np.mean(pos_vals)), 5) if len(pos_vals) else 0.0,
                "mean_negative_impact": round(float(np.mean(neg_vals)), 5) if len(neg_vals) else 0.0,
            }
        )

    importance_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    top_features = [r["feature"] for r in importance_rows[:top_k_dependence]]
    orig_idx_map = {feat: idx for idx, feat in enumerate(orig_order)}

    # Build normalized color scale (0..1) per feature for beeswarm
    beeswarm_points: list[dict[str, Any]] = []
    dependence_plots: dict[str, dict[str, Any]] = {}

    # Choose top secondary feature for interaction coloring in dependence plots
    top_driver = top_features[0] if top_features else "tenure"

    for feat in top_features:
        j = orig_idx_map[feat]
        shap_col = grouped_matrix[:, j]
        raw_series = eng_df[feat] if feat in eng_df.columns else pd.Series([None] * len(eng_df))
        is_numeric = pd.api.types.is_numeric_dtype(raw_series)

        if is_numeric:
            num_vals = pd.to_numeric(raw_series, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            vmin, vmax = float(np.min(num_vals)), float(np.max(num_vals))
            norm_vals = (num_vals - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(num_vals, 0.5)
            display_vals = [round(float(v), 2) for v in num_vals]
        else:
            str_vals = raw_series.astype(str).tolist()
            cats = sorted(set(str_vals))
            cat_map = {c: idx for idx, c in enumerate(cats)}
            codes = np.array([cat_map[v] for v in str_vals], dtype=float)
            norm_vals = codes / max(len(cats) - 1, 1)
            display_vals = str_vals

        label = FEATURE_LABELS.get(feat, feat)
        for row_i in range(len(shap_col)):
            beeswarm_points.append(
                {
                    "feature": feat,
                    "label": label,
                    "shap_value": round(float(shap_col[row_i]), 5),
                    "feature_value": display_vals[row_i],
                    "normalized_value": round(float(norm_vals[row_i]), 4),
                }
            )

        color_feat = top_features[1] if feat == top_driver and len(top_features) > 1 else top_driver
        color_series = eng_df[color_feat] if color_feat in eng_df.columns else raw_series
        dependence_plots[feat] = {
            "feature": feat,
            "label": label,
            "is_numeric": bool(is_numeric),
            "feature_values": display_vals,
            "shap_values": [round(float(v), 5) for v in shap_col],
            "color_feature": FEATURE_LABELS.get(color_feat, color_feat),
            "color_values": [
                round(float(v), 2)
                if isinstance(v, (int, float, np.number))
                else str(v)
                for v in color_series.tolist()
            ],
        }

    return {
        "explainer_type": explainer_name,
        "output_space": output_space,
        "base_value": round(base_value, 5),
        "sample_size": int(len(canonical_sample)),
        "importance": importance_rows,
        "beeswarm_points": beeswarm_points,
        "dependence": dependence_plots,
        "disclaimer": SHAP_DISCLAIMER,
    }


def save_global_shap_artifacts(
    artifact_dir: Path,
    global_summary: dict[str, Any],
) -> None:
    """Persist precomputed global SHAP importance and arrays inside artifacts/<version>/."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    json_path = artifact_dir / "shap_global.json"
    npz_path = artifact_dir / "shap_global.npz"

    json_path.write_text(json.dumps(global_summary, indent=2), encoding="utf-8")
    features = np.asarray([r["feature"] for r in global_summary["importance"]], dtype=str)
    mean_abs = np.asarray([r["mean_abs_shap"] for r in global_summary["importance"]], dtype=float)
    np.savez(npz_path, features=features, mean_abs_shap=mean_abs)


def load_cached_global_shap(artifact_dir: Path) -> dict[str, Any] | None:
    """Load precomputed global SHAP summary from disk if present."""
    json_path = artifact_dir / "shap_global.json"
    if not json_path.is_file():
        return None
    return json.loads(json_path.read_text(encoding="utf-8"))


def load_base_estimator(artifact_dir: Path) -> Any:
    """Load the uncalibrated base_estimator.joblib saved alongside pipeline.joblib."""
    base_path = artifact_dir / "base_estimator.joblib"
    if not base_path.is_file():
        raise FileNotFoundError(f"Base estimator artifact missing: {base_path}")
    return joblib.load(base_path)
