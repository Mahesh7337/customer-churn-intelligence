from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.features import TelcoFeatureEngineer, normalize_to_canonical_df

SEGMENTATION_NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "addon_count",
    "contract_months",
    "is_auto_pay",
]

SEGMENTATION_CATEGORICAL_FEATURES = [
    "InternetService",
    "PaymentMethod",
]

ALL_SEGMENTATION_FEATURES = SEGMENTATION_NUMERIC_FEATURES + SEGMENTATION_CATEGORICAL_FEATURES


class SegmentationFeatureSelector(BaseEstimator, TransformerMixin):
    """Prepare non-leaky behavioral/billing features for K-Means clustering.

    Reuses TelcoFeatureEngineer and explicitly excludes customerID, Churn,
    protected demographics, and any predicted probabilities.
    """

    def __init__(self) -> None:
        self._engineer = TelcoFeatureEngineer()

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SegmentationFeatureSelector":
        canonical = normalize_to_canonical_df(X)
        self._engineer.fit(canonical)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        canonical = normalize_to_canonical_df(X)
        eng_df = self._engineer.transform(canonical)
        return eng_df[ALL_SEGMENTATION_FEATURES].copy()


def build_segmentation_preprocessor() -> Pipeline:
    """Build reusable preprocessing pipeline for K-Means clustering."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    col_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, SEGMENTATION_NUMERIC_FEATURES),
            ("cat", categorical_pipe, SEGMENTATION_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(
        steps=[
            ("select_features", SegmentationFeatureSelector()),
            ("column_transformer", col_transformer),
        ]
    )


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a saved segmentation artifact."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_segmentation_pipeline(artifact_path: Path, expected_sha256: str) -> Any:
    """Verify SHA-256 checksum before deserializing a segmentation pipeline."""
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Segmentation artifact not found: {artifact_path}")
    actual = compute_sha256(artifact_path)
    if actual != expected_sha256:
        raise ValueError(
            f"Segmentation artifact SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return joblib.load(artifact_path)


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
    random_seed: int = 42,
    silhouette_sample_size: int = 3000,
) -> list[dict[str, Any]]:
    """Evaluate Elbow inertia, Silhouette score, and multi-seed ARI stability across k values."""
    results: list[dict[str, Any]] = []
    n_rows = X_scaled.shape[0]
    sample_n = min(n_rows, silhouette_sample_size)
    stability_seeds = [random_seed, random_seed + 59, random_seed + 160]

    for k in range(k_min, k_max + 1):
        if k >= n_rows:
            break
        labels_by_seed: list[np.ndarray] = []
        primary_km: KMeans | None = None
        for idx, seed in enumerate(stability_seeds):
            km = KMeans(n_clusters=k, n_init=10, random_state=seed)
            lbls = km.fit_predict(X_scaled)
            labels_by_seed.append(lbls)
            if idx == 0:
                primary_km = km

        assert primary_km is not None
        sil = float(
            silhouette_score(
                X_scaled,
                labels_by_seed[0],
                sample_size=sample_n if sample_n < n_rows else None,
                random_state=random_seed,
            )
        )
        ari_scores = [
            float(adjusted_rand_score(labels_by_seed[0], labels_by_seed[i]))
            for i in range(1, len(labels_by_seed))
        ]
        results.append(
            {
                "k": int(k),
                "inertia": round(float(primary_km.inertia_), 2),
                "silhouette": round(sil, 4),
                "stability_ari": round(float(np.mean(ari_scores)), 4),
            }
        )
    return results


def select_optimal_k(k_evaluation: list[dict[str, Any]]) -> tuple[int, str]:
    """Select optimal cluster count k using silhouette, stability, and elbow marginal gain."""
    if not k_evaluation:
        raise ValueError("k_evaluation list cannot be empty.")
    if len(k_evaluation) == 1:
        only = k_evaluation[0]
        return int(only["k"]), f"Only one candidate k={only['k']} was evaluated."

    # Normalize silhouette and stability, and prefer interpretable k (>=3 if competitive)
    sil_vals = [row["silhouette"] for row in k_evaluation]
    max_sil = max(sil_vals)

    # Compute relative inertia drop at each step
    drops: dict[int, float] = {}
    for idx in range(1, len(k_evaluation)):
        prev_in = k_evaluation[idx - 1]["inertia"]
        curr_in = k_evaluation[idx]["inertia"]
        drops[int(k_evaluation[idx]["k"])] = (prev_in - curr_in) / max(prev_in, 1e-9)

    # Score each candidate: silhouette (0.55) + stability (0.30) + normalized inertia drop (0.15)
    best_row = max(
        k_evaluation,
        key=lambda r: (
            0.55 * (r["silhouette"] / max(max_sil, 1e-9))
            + 0.30 * r["stability_ari"]
            + 0.15 * drops.get(int(r["k"]), 0.0)
        ),
    )
    chosen_k = int(best_row["k"])
    reason = (
        f"Selected k={chosen_k} based on multi-metric evaluation across k={k_evaluation[0]['k']}..{k_evaluation[-1]['k']}: "
        f"silhouette={best_row['silhouette']:.4f}, multi-seed stability ARI={best_row['stability_ari']:.4f}, "
        f"and inertia={best_row['inertia']:,.2f}."
    )
    return chosen_k, reason


def _distribution_counts(series: pd.Series) -> dict[str, dict[str, Any]]:
    counts = series.astype(str).value_counts()
    total = max(int(len(series)), 1)
    return {
        str(val): {"count": int(cnt), "pct": round((int(cnt) / total) * 100.0, 2)}
        for val, cnt in counts.items()
    }


def _build_cluster_description(profile: dict[str, Any]) -> str:
    """Build a purely factual, data-derived description from observed cluster statistics."""
    top_contract = next(iter(profile["contract_distribution"].keys()), "N/A")
    top_contract_pct = profile["contract_distribution"].get(top_contract, {}).get("pct", 0.0)
    top_internet = next(iter(profile["internet_service_distribution"].keys()), "N/A")
    top_internet_pct = (
        profile["internet_service_distribution"].get(top_internet, {}).get("pct", 0.0)
    )
    top_payment = next(iter(profile["payment_method_distribution"].keys()), "N/A")
    return (
        f"{profile['customer_count']:,} customers ({profile['customer_share_pct']:.1f}%): "
        f"avg tenure {profile['avg_tenure']:.1f} mo, avg monthly ${profile['avg_monthly_charges']:.2f}, "
        f"avg {profile['avg_addon_count']:.1f} add-ons; "
        f"predominantly {top_contract} ({top_contract_pct:.1f}%), "
        f"{top_internet} ({top_internet_pct:.1f}%), and {top_payment}."
    )


def profile_clusters(
    canonical_df: pd.DataFrame,
    labels: np.ndarray,
    predicted_probs: pd.Series | None = None,
) -> list[dict[str, Any]]:
    """Compute factual summary profiles per cluster without assuming unverified labels."""
    eng_df = TelcoFeatureEngineer().fit_transform(canonical_df)
    work = canonical_df.copy()
    work["_cluster"] = labels
    work["_addon_count"] = eng_df["addon_count"].values
    if predicted_probs is not None:
        work["_pred_prob"] = pd.to_numeric(predicted_probs, errors="coerce").values

    total_customers = max(len(work), 1)
    profiles: list[dict[str, Any]] = []

    for cluster_no in sorted(work["_cluster"].unique()):
        sub = work[work["_cluster"] == cluster_no]
        count = int(len(sub))
        tc = pd.to_numeric(sub["TotalCharges"], errors="coerce").dropna()
        churn_series = (
            sub["Churn"].map({"Yes": 1, "No": 0, True: 1, False: 0}).dropna()
            if "Churn" in sub.columns
            else pd.Series(dtype=float)
        )
        obs_churn_pct = (
            round(float(churn_series.mean() * 100.0), 2) if len(churn_series) > 0 else None
        )
        avg_risk_pct: float | None = None
        if "_pred_prob" in sub.columns:
            valid_p = sub["_pred_prob"].dropna()
            if len(valid_p) > 0:
                avg_risk_pct = round(float(valid_p.mean() * 100.0), 2)

        profile: dict[str, Any] = {
            "cluster_no": int(cluster_no),
            "default_name": f"Cluster {int(cluster_no) + 1}",
            "customer_count": count,
            "customer_share_pct": round((count / total_customers) * 100.0, 2),
            "avg_tenure": round(float(pd.to_numeric(sub["tenure"]).mean()), 2),
            "median_tenure": round(float(pd.to_numeric(sub["tenure"]).median()), 2),
            "avg_monthly_charges": round(
                float(pd.to_numeric(sub["MonthlyCharges"]).mean()), 2
            ),
            "median_monthly_charges": round(
                float(pd.to_numeric(sub["MonthlyCharges"]).median()), 2
            ),
            "avg_total_charges": round(float(tc.mean()), 2) if len(tc) > 0 else 0.0,
            "avg_addon_count": round(float(sub["_addon_count"].mean()), 2),
            "contract_distribution": _distribution_counts(sub["Contract"]),
            "internet_service_distribution": _distribution_counts(sub["InternetService"]),
            "payment_method_distribution": _distribution_counts(sub["PaymentMethod"]),
            "observed_churn_pct": obs_churn_pct,
            "avg_predicted_risk_pct": avg_risk_pct,
        }
        profile["description"] = _build_cluster_description(profile)
        profiles.append(profile)

    return profiles


def run_kmeans_segmentation(
    df: pd.DataFrame,
    *,
    k: int | None = None,
    k_min: int = 2,
    k_max: int = 8,
    random_seed: int = 42,
    artifact_root: Path = Path("artifacts/segments"),
    run_tag: str | None = None,
    predicted_probs: pd.Series | None = None,
) -> dict[str, Any]:
    """Fit preprocessing + K-Means segmentation, select/validate k, profile, and save artifacts."""
    if df.empty:
        raise ValueError("Cannot run customer segmentation on an empty dataset.")

    canonical = normalize_to_canonical_df(df).reset_index(drop=True)
    customer_ids = (
        canonical["customerID"].astype(str)
        if "customerID" in canonical.columns
        else pd.Series([f"row-{i}" for i in range(len(canonical))])
    )

    preprocessor = build_segmentation_preprocessor()
    X_scaled = preprocessor.fit_transform(canonical)

    k_evaluation = evaluate_k_range(
        X_scaled,
        k_min=k_min,
        k_max=min(k_max, max(2, len(canonical) - 1)),
        random_seed=random_seed,
    )

    if k is None:
        chosen_k, selection_reason = select_optimal_k(k_evaluation)
    else:
        if k < 2 or k > 8:
            raise ValueError("Number of clusters k must be between 2 and 8.")
        chosen_k = int(k)
        matched = next((row for row in k_evaluation if row["k"] == chosen_k), None)
        if matched:
            selection_reason = (
                f"User selected k={chosen_k} (silhouette={matched['silhouette']:.4f}, "
                f"stability ARI={matched['stability_ari']:.4f}, inertia={matched['inertia']:,.2f})."
            )
        else:
            selection_reason = f"User selected k={chosen_k}."

    kmeans = KMeans(n_clusters=chosen_k, n_init=20, random_state=random_seed)
    labels = kmeans.fit_predict(X_scaled)
    final_silhouette = round(
        float(
            silhouette_score(
                X_scaled,
                labels,
                sample_size=min(len(X_scaled), 3000) if len(X_scaled) > 3000 else None,
                random_state=random_seed,
            )
        ),
        4,
    )

    full_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("kmeans", kmeans),
        ]
    )

    pca = PCA(n_components=2, random_state=random_seed)
    coords = pca.fit_transform(X_scaled)
    pca_variance = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    profiles = profile_clusters(canonical, labels, predicted_probs=predicted_probs)

    tag = run_tag or datetime.now(timezone.utc).strftime("seg_%Y%m%d_%H%M%S")
    run_dir = artifact_root / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = run_dir / "segmentation_pipeline.joblib"
    pca_path = run_dir / "pca.joblib"
    joblib.dump(full_pipeline, pipeline_path)
    joblib.dump(pca, pca_path)
    artifact_sha256 = compute_sha256(pipeline_path)

    assignments_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "cluster_no": labels.astype(int),
            "pca_1": np.round(coords[:, 0], 5),
            "pca_2": np.round(coords[:, 1], 5),
        }
    )
    assignments_df.to_parquet(run_dir / "assignments.parquet", index=False)

    metadata = {
        "run_tag": tag,
        "k": chosen_k,
        "features": ALL_SEGMENTATION_FEATURES,
        "excluded_from_clustering": ["customerID", "Churn", "gender", "SeniorCitizen", "probability"],
        "silhouette": final_silhouette,
        "inertia": round(float(kmeans.inertia_), 2),
        "pca_variance_ratio": pca_variance,
        "k_evaluation": k_evaluation,
        "selection_reason": selection_reason,
        "random_seed": random_seed,
        "artifact_path": pipeline_path.as_posix(),
        "artifact_sha256": artifact_sha256,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "run_tag": tag,
        "k": chosen_k,
        "features": ALL_SEGMENTATION_FEATURES,
        "silhouette": final_silhouette,
        "inertia": round(float(kmeans.inertia_), 2),
        "pca_variance_ratio": pca_variance,
        "k_evaluation": k_evaluation,
        "selection_reason": selection_reason,
        "artifact_path": pipeline_path.as_posix(),
        "artifact_sha256": artifact_sha256,
        "profiles": profiles,
        "assignments": assignments_df.to_dict(orient="records"),
    }
