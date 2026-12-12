import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data import load_and_validate_csv
from ml.predict import ArtifactIntegrityError, load_verified_pipeline, predict_dataframe
from ml.train import train_and_compare_models

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _stratified_subset(n_per_class: int = 120) -> pd.DataFrame:
    ingested = load_and_validate_csv(REAL_CSV_PATH)
    df = pd.DataFrame(ingested.records)
    yes_rows = df[df["churn"] == True].head(n_per_class)  # noqa: E712
    no_rows = df[df["churn"] == False].head(n_per_class)  # noqa: E712
    return pd.concat([yes_rows, no_rows], ignore_index=True)


def test_four_model_training_artifacts_leakage_and_reload_parity(tmp_path: Path) -> None:
    """Train all 4 models on real Telco subset, verify no leakage, bounds, and reload parity."""
    subset_df = _stratified_subset(n_per_class=100)
    artifact_root = tmp_path / "artifacts"

    summary = train_and_compare_models(
        df=subset_df,
        artifact_root=artifact_root,
        dataset_sha256="test-dataset-sha",
        version_prefix="test_run",
        n_iter_override=2,
        cv_folds_override=2,
    )

    assert len(summary["models"]) == 4
    assert summary["selected_model_key"] in {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    }
    assert summary["train_rows"] == 160
    assert summary["test_rows"] == 40

    selected_meta = next(m for m in summary["models"] if m["is_active"])
    selected_dir = Path(selected_meta["artifact_path"]).parent
    meta_json = json.loads((selected_dir / "metadata.json").read_text(encoding="utf-8"))

    # Leakage checks: customerID, gender, SeniorCitizen, Churn excluded from model features
    for forbidden in ("customerID", "customer_id", "gender", "SeniorCitizen", "Churn", "churn"):
        assert forbidden not in meta_json["feature_columns"]

    # Beats majority baseline on CV PR-AUC
    selected_cv_pr = selected_meta["metrics"]["cv_metrics"]["pr_auc_mean"]
    baseline_cv_pr = summary["majority_baseline"]["cv_pr_auc_mean"]
    assert selected_cv_pr > baseline_cv_pr

    # Probability bounds in OOF and held-out test predictions
    oof_df = pd.read_parquet(selected_dir / "oof_predictions.parquet")
    test_df = pd.read_parquet(selected_dir / "test_predictions.parquet")
    assert ((oof_df["probability"] >= 0.0) & (oof_df["probability"] <= 1.0)).all()
    assert ((test_df["probability"] >= 0.0) & (test_df["probability"] <= 1.0)).all()

    # Verify SHA-256 enforcement and reload parity
    with pytest.raises(ArtifactIntegrityError):
        load_verified_pipeline(Path(selected_meta["artifact_path"]), "0" * 64)

    loaded_pipeline = load_verified_pipeline(
        Path(selected_meta["artifact_path"]), selected_meta["artifact_sha256"]
    )
    sample_rows = subset_df.head(5).copy()
    preds_batch = predict_dataframe(
        loaded_pipeline, sample_rows, threshold=selected_meta["threshold"]
    )
    preds_single = [
        predict_dataframe(
            loaded_pipeline, sample_rows.iloc[[i]], threshold=selected_meta["threshold"]
        )[0]
        for i in range(len(sample_rows))
    ]
    assert np.allclose(
        [p["probability"] for p in preds_batch],
        [p["probability"] for p in preds_single],
        atol=1e-7,
    )
    assert all(p["risk_band"] in {"low", "medium", "high"} for p in preds_batch)
