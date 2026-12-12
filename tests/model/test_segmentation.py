from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data import load_and_validate_csv
from ml.segment import (
    ALL_SEGMENTATION_FEATURES,
    build_segmentation_preprocessor,
    evaluate_k_range,
    load_verified_segmentation_pipeline,
    run_kmeans_segmentation,
    select_optimal_k,
)

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _sample_telco_df(n_rows: int = 180) -> pd.DataFrame:
    ingested = load_and_validate_csv(REAL_CSV_PATH)
    return pd.DataFrame(ingested.records[:n_rows])


def test_segmentation_preprocessor_excludes_id_churn_and_demographics() -> None:
    """Preprocessor ignores customerID, Churn, gender, SeniorCitizen, and handles NaNs."""
    df = _sample_telco_df(80)
    pre = build_segmentation_preprocessor()
    X_orig = pre.fit_transform(df)

    selector_cols = list(pre.named_steps["select_features"].transform(df).columns)
    assert selector_cols == ALL_SEGMENTATION_FEATURES
    for forbidden in ("customerID", "customer_id", "Churn", "churn", "gender", "SeniorCitizen"):
        assert forbidden not in selector_cols

    # Flip Churn, gender, SeniorCitizen, and customer_id -> transformed matrix must be identical
    df_mutated = df.copy()
    df_mutated["customer_id"] = [f"MUT-{i}" for i in range(len(df_mutated))]
    df_mutated["churn"] = df_mutated["churn"].map({"Yes": "No", "No": "Yes"})
    df_mutated["gender"] = "Female"
    df_mutated["senior_citizen"] = 1
    X_mutated = pre.transform(df_mutated)
    np.testing.assert_allclose(X_orig, X_mutated)

    # Missing TotalCharges is safely imputed without raising or producing NaNs
    df_missing = df.head(10).copy()
    df_missing.loc[df_missing.index[0], "total_charges"] = None
    X_imputed = pre.transform(df_missing)
    assert not np.isnan(X_imputed).any()


def test_optimal_k_evaluation_and_reproducible_artifacts(tmp_path: Path) -> None:
    """K-Means evaluation covers k=2..8, stays reproducible, and verifies SHA-256 artifacts."""
    df = _sample_telco_df(200)
    res_a = run_kmeans_segmentation(
        df,
        k=None,
        k_min=2,
        k_max=6,
        random_seed=42,
        artifact_root=tmp_path / "run_a",
        run_tag="seg_a",
    )
    res_b = run_kmeans_segmentation(
        df,
        k=res_a["k"],
        k_min=2,
        k_max=6,
        random_seed=42,
        artifact_root=tmp_path / "run_b",
        run_tag="seg_b",
    )

    assert [row["k"] for row in res_a["k_evaluation"]] == [2, 3, 4, 5, 6]
    assert all(row["inertia"] > 0 for row in res_a["k_evaluation"])
    assert all(-1.0 <= row["silhouette"] <= 1.0 for row in res_a["k_evaluation"])
    assert res_a["k"] in {2, 3, 4, 5, 6}
    assert res_a["silhouette"] == res_b["silhouette"]
    assert res_a["assignments"] == res_b["assignments"]

    # Customer IDs map 1-to-1 and cluster counts sum exactly to dataset size
    assigned_ids = [row["customer_id"] for row in res_a["assignments"]]
    assert assigned_ids == df["customer_id"].astype(str).tolist()
    assert sum(p["customer_count"] for p in res_a["profiles"]) == len(df)
    for profile in res_a["profiles"]:
        assert profile["observed_churn_pct"] is not None
        assert profile["description"]

    # Saved pipeline loads cleanly and predicts identical labels
    loaded_pipe = load_verified_segmentation_pipeline(
        Path(res_a["artifact_path"]), res_a["artifact_sha256"]
    )
    predicted_labels = loaded_pipe.predict(df).tolist()
    assert predicted_labels == [row["cluster_no"] for row in res_a["assignments"]]

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_segmentation_pipeline(Path(res_a["artifact_path"]), "0" * 64)


def test_select_optimal_k_rejects_empty_and_accepts_non_three() -> None:
    """Optimal k selection picks strongest metric winner rather than hardcoding 3."""
    with pytest.raises(ValueError, match="empty"):
        select_optimal_k([])

    candidates = [
        {"k": 2, "inertia": 5000.0, "silhouette": 0.25, "stability_ari": 0.90},
        {"k": 3, "inertia": 4500.0, "silhouette": 0.22, "stability_ari": 0.85},
        {"k": 4, "inertia": 3200.0, "silhouette": 0.42, "stability_ari": 0.98},
    ]
    chosen_k, reason = select_optimal_k(candidates)
    assert chosen_k == 4
    assert "k=4" in reason


def test_evaluate_k_range_respects_sample_size() -> None:
    """evaluate_k_range caps candidate k below row count and computes inertia strictly decreasing."""
    df = _sample_telco_df(40)
    pre = build_segmentation_preprocessor()
    X = pre.fit_transform(df)
    evals = evaluate_k_range(X, k_min=2, k_max=5, random_seed=42)
    assert len(evals) == 4
    assert evals[0]["inertia"] > evals[-1]["inertia"]
