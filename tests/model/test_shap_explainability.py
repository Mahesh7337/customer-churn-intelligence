from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data import load_and_validate_csv
from ml.explain import (
    SHAP_DISCLAIMER,
    compute_global_shap_summary,
    explain_single_row,
    load_base_estimator,
    load_cached_global_shap,
    map_transformed_to_original_feature,
    save_global_shap_artifacts,
)
from ml.train import train_and_compare_models

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _stratified_subset(n_per_class: int = 80) -> pd.DataFrame:
    ingested = load_and_validate_csv(REAL_CSV_PATH)
    df = pd.DataFrame(ingested.records)
    yes_rows = df[df["churn"] == True].head(n_per_class)  # noqa: E712
    no_rows = df[df["churn"] == False].head(n_per_class)  # noqa: E712
    return pd.concat([yes_rows, no_rows], ignore_index=True)


def test_feature_name_mapping_groups_one_hot_columns() -> None:
    """Transformed ColumnTransformer names map cleanly back to original/engineered names."""
    assert map_transformed_to_original_feature("num__tenure") == "tenure"
    assert map_transformed_to_original_feature("num__is_month_to_month") == "is_month_to_month"
    assert map_transformed_to_original_feature("cat__Contract_Month-to-month") == "Contract"
    assert map_transformed_to_original_feature("cat__PaymentMethod_Electronic check") == "PaymentMethod"
    assert map_transformed_to_original_feature("cat__tenure_group_0-12m") == "tenure_group"


@pytest.mark.parametrize(
    ("algo", "expected_explainer", "expected_space"),
    [
        ("logistic_regression", "LinearExplainer", "log-odds"),
        ("random_forest", "TreeExplainer", "probability"),
        ("xgboost", "TreeExplainer", "log-odds"),
        ("lightgbm", "TreeExplainer", "log-odds"),
    ],
)
def test_shap_smoke_and_additivity_per_model(
    tmp_path: Path,
    algo: str,
    expected_explainer: str,
    expected_space: str,
) -> None:
    """Every supported algorithm works with SHAP, preserves additivity, and excludes IDs."""
    subset_df = _stratified_subset(n_per_class=60)
    summary = train_and_compare_models(
        df=subset_df,
        artifact_root=tmp_path / "artifacts",
        dataset_sha256="shap-smoke",
        version_prefix="shap_smoke",
        n_iter_override=1,
        cv_folds_override=2,
        model_keys=[algo],
    )
    model_meta = summary["models"][0]
    artifact_dir = Path(model_meta["artifact_path"]).parent
    base_pipe = load_base_estimator(artifact_dir)

    bg_df = subset_df.iloc[:40].copy()
    sample_df = subset_df.iloc[40:65].copy()

    local = explain_single_row(
        base_pipeline=base_pipe,
        algorithm=algo,
        row_df=sample_df.iloc[[0]],
        background_df=bg_df,
    )
    assert local["explainer_type"] == expected_explainer
    assert local["output_space"] == expected_space
    assert local["disclaimer"] == SHAP_DISCLAIMER
    assert np.isclose(
        local["reconstructed_probability"],
        local["uncalibrated_probability"],
        atol=1e-3,
    )

    feature_names = {c["feature"] for c in local["contributions"]}
    assert "Contract" in feature_names
    assert "tenure" in feature_names
    for forbidden in ("customerID", "customer_id", "gender", "SeniorCitizen", "Churn"):
        assert forbidden not in feature_names

    global_summary = compute_global_shap_summary(
        base_pipeline=base_pipe,
        algorithm=algo,
        sample_df=sample_df,
        background_df=bg_df,
    )
    assert global_summary["sample_size"] == len(sample_df)
    assert len(global_summary["importance"]) == len(local["contributions"])
    assert len(global_summary["beeswarm_points"]) > 0
    assert len(global_summary["dependence"]) > 0

    save_global_shap_artifacts(artifact_dir, global_summary)
    assert (artifact_dir / "shap_global.npz").is_file()
    reloaded = load_cached_global_shap(artifact_dir)
    assert reloaded is not None
    assert reloaded["importance"][0]["feature"] == global_summary["importance"][0]["feature"]
