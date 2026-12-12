from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.db.models import Cluster, SegmentationRun
from backend.app.repositories import (
    customer_repository,
    prediction_repository,
    segmentation_repository,
)
from ml.segment import run_kmeans_segmentation


def _cluster_to_schema_dict(cluster: Cluster) -> dict[str, Any]:
    prof = dict(cluster.profile or {})
    return {
        "id": cluster.id,
        "cluster_no": cluster.cluster_no,
        "name": cluster.name,
        "customer_count": int(prof.get("customer_count", 0)),
        "customer_share_pct": float(prof.get("customer_share_pct", 0.0)),
        "avg_tenure": float(prof.get("avg_tenure", 0.0)),
        "median_tenure": float(prof.get("median_tenure", 0.0)),
        "avg_monthly_charges": float(prof.get("avg_monthly_charges", 0.0)),
        "median_monthly_charges": float(prof.get("median_monthly_charges", 0.0)),
        "avg_total_charges": float(prof.get("avg_total_charges", 0.0)),
        "avg_addon_count": float(prof.get("avg_addon_count", 0.0)),
        "contract_distribution": dict(prof.get("contract_distribution", {})),
        "internet_service_distribution": dict(prof.get("internet_service_distribution", {})),
        "payment_method_distribution": dict(prof.get("payment_method_distribution", {})),
        "observed_churn_pct": prof.get("observed_churn_pct"),
        "avg_predicted_risk_pct": prof.get("avg_predicted_risk_pct"),
        "description": str(prof.get("description", "")),
    }


def _load_run_metadata(run: SegmentationRun) -> dict[str, Any]:
    meta_path = Path(run.artifact_path).parent / "metadata.json"
    if not meta_path.is_file():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _load_pca_coords(run: SegmentationRun) -> dict[str, tuple[float, float]]:
    assign_path = Path(run.artifact_path).parent / "assignments.parquet"
    if not assign_path.is_file():
        return {}
    df = pd.read_parquet(assign_path)
    return {
        str(row["customer_id"]): (float(row["pca_1"]), float(row["pca_2"]))
        for _, row in df.iterrows()
    }


def _compute_value_x_risk(
    db: Session,
    customers_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Cross-tabulate MonthlyCharges value tier against predicted risk band."""
    if not customers_rows:
        return []
    ids = [r["customer_id"] for r in customers_rows]
    preds: dict[str, Any] = {}
    for start in range(0, len(ids), 500):
        preds.update(
            prediction_repository.get_latest_predictions_by_customer_ids(
                db, ids[start : start + 500]
            )
        )
    if not preds:
        return []

    charges = [r["monthly_charges"] for r in customers_rows]
    median_charge = float(pd.Series(charges).median())
    buckets: dict[tuple[str, str], dict[str, Any]] = {}

    for row in customers_rows:
        pred = preds.get(row["customer_id"])
        if pred is None:
            continue
        val_tier = "High Value (>= median)" if row["monthly_charges"] >= median_charge else "Standard Value (< median)"
        risk_tier = str(pred.risk_band).capitalize()
        key = (val_tier, risk_tier)
        cell = buckets.setdefault(
            key,
            {
                "value_tier": val_tier,
                "risk_band": risk_tier,
                "customers": 0,
                "total_monthly_charges": 0.0,
            },
        )
        cell["customers"] += 1
        cell["total_monthly_charges"] = round(
            cell["total_monthly_charges"] + row["monthly_charges"], 2
        )

    return list(buckets.values())


def run_and_persist_segmentation(
    db: Session,
    settings: Settings,
    *,
    k: int | None = None,
) -> dict[str, Any]:
    """Run K-Means clustering on persisted customers and store assignments in DB."""
    df = customer_repository.fetch_all_customers_df(db)
    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No customer records found in database. Ingest the dataset first.",
        )

    # Fetch latest predicted probabilities for descriptive cluster profiling ONLY
    ids = df["customer_id"].astype(str).tolist()
    preds_map: dict[str, float] = {}
    for start in range(0, len(ids), 500):
        batch_preds = prediction_repository.get_latest_predictions_by_customer_ids(
            db, ids[start : start + 500]
        )
        for cid, pred in batch_preds.items():
            preds_map[cid] = float(pred.probability)
    pred_series = df["customer_id"].map(preds_map) if preds_map else None

    result = run_kmeans_segmentation(
        df=df,
        k=k,
        artifact_root=settings.model_dir / "segments",
        predicted_probs=pred_series,
    )

    run, _ = segmentation_repository.save_segmentation_run(
        db,
        k=result["k"],
        features=result["features"],
        silhouette=result["silhouette"],
        artifact_path=result["artifact_path"],
        profiles=result["profiles"],
        assignments=result["assignments"],
    )

    return get_active_segmentation_payload(db, run_override=run)


def get_active_segmentation_payload(
    db: Session,
    *,
    cluster_no: int | None = None,
    contract: str | None = None,
    internet_service: str | None = None,
    run_override: SegmentationRun | None = None,
) -> dict[str, Any]:
    """Return active segmentation summary, profiles, PCA scatter points, and Value x Risk."""
    run = run_override or segmentation_repository.get_active_run(db)
    if run is None:
        return {
            "run_id": None,
            "k": None,
            "features": [],
            "silhouette": None,
            "inertia": None,
            "pca_variance_ratio": [],
            "k_evaluation": [],
            "selection_reason": None,
            "total_customers": 0,
            "filtered_customers": 0,
            "clusters": [],
            "pca_points": [],
            "value_x_risk": [],
            "created_at": None,
        }

    clusters = segmentation_repository.get_clusters_for_run(db, run.id)
    meta = _load_run_metadata(run)
    pca_coords = _load_pca_coords(run)

    all_rows = segmentation_repository.get_segmented_customers(db, run.id)
    filtered_rows = (
        segmentation_repository.get_segmented_customers(
            db,
            run.id,
            cluster_no=cluster_no,
            contract=contract,
            internet_service=internet_service,
        )
        if any(v is not None for v in (cluster_no, contract, internet_service))
        else all_rows
    )

    # Sample evenly up to 1,500 points for responsive browser PCA scatter rendering
    max_scatter = 1500
    step = max(1, len(filtered_rows) // max_scatter) if len(filtered_rows) > max_scatter else 1
    sampled_rows = filtered_rows[::step][:max_scatter]

    pca_points: list[dict[str, Any]] = []
    for r in sampled_rows:
        p1, p2 = pca_coords.get(r["customer_id"], (0.0, 0.0))
        pca_points.append(
            {
                "customer_id": r["customer_id"],
                "cluster_no": r["cluster_no"],
                "cluster_name": r["cluster_name"],
                "pca_1": p1,
                "pca_2": p2,
                "tenure": r["tenure"],
                "monthly_charges": r["monthly_charges"],
                "contract": r["contract"],
                "internet_service": r["internet_service"],
            }
        )

    return {
        "run_id": run.id,
        "k": run.k,
        "features": list(run.features),
        "silhouette": float(run.silhouette),
        "inertia": meta.get("inertia"),
        "pca_variance_ratio": meta.get("pca_variance_ratio", []),
        "k_evaluation": meta.get("k_evaluation", []),
        "selection_reason": meta.get("selection_reason"),
        "total_customers": len(all_rows),
        "filtered_customers": len(filtered_rows),
        "clusters": [_cluster_to_schema_dict(c) for c in clusters],
        "pca_points": pca_points,
        "value_x_risk": _compute_value_x_risk(db, filtered_rows),
        "created_at": run.created_at,
    }


def get_cluster_profiles_payload(db: Session) -> dict[str, Any]:
    """Return cluster profiles and sizes for the active segmentation run."""
    run = segmentation_repository.get_active_run(db)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active segmentation run found. Run clustering first.",
        )
    clusters = segmentation_repository.get_clusters_for_run(db, run.id)
    return {
        "run_id": run.id,
        "k": run.k,
        "silhouette": float(run.silhouette),
        "clusters": [_cluster_to_schema_dict(c) for c in clusters],
    }


def get_customer_cluster_payload(db: Session, customer_id: str) -> dict[str, Any]:
    """Look up an individual customer's cluster assignment and profile."""
    cleaned = customer_id.strip()
    customer = customer_repository.get_customer_by_id(db, cleaned)
    if customer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer '{cleaned}' not found.",
        )

    run = segmentation_repository.get_active_run(db)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active segmentation run found. Run clustering first.",
        )

    joined = segmentation_repository.get_customer_segment_detail(db, run.id, cleaned)
    if joined is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer '{cleaned}' has no cluster assignment in the active run.",
        )
    _, cluster, cust = joined
    latest_pred = prediction_repository.get_latest_predictions_by_customer_ids(
        db, [cust.customer_id]
    ).get(cust.customer_id)

    return {
        "customer_id": cust.customer_id,
        "run_id": run.id,
        "cluster_id": cluster.id,
        "cluster_no": cluster.cluster_no,
        "cluster_name": cluster.name,
        "tenure": int(cust.tenure),
        "contract": cust.contract,
        "internet_service": cust.internet_service,
        "payment_method": cust.payment_method,
        "monthly_charges": float(cust.monthly_charges),
        "total_charges": float(cust.total_charges) if cust.total_charges is not None else None,
        "churn": cust.churn,
        "probability": float(latest_pred.probability) if latest_pred else None,
        "risk_band": latest_pred.risk_band if latest_pred else None,
        "cluster_profile": _cluster_to_schema_dict(cluster),
    }


def rename_cluster_payload(db: Session, cluster_id: UUID, name: str) -> dict[str, Any]:
    """Rename a cluster and return its updated profile."""
    updated = segmentation_repository.rename_cluster(db, cluster_id, name)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cluster '{cluster_id}' not found.",
        )
    return _cluster_to_schema_dict(updated)
