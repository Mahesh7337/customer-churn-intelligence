from __future__ import annotations

import json
import logging
import os
import sys
import tarfile
import tempfile
import zipfile
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings, get_settings  # noqa: E402
from backend.app.db.base import Base  # noqa: E402
from backend.app.db.models import (  # noqa: E402
    Customer,
    ModelVersion,
    Prediction,
    Recommendation,
    SegmentationRun,
)
from backend.app.db.session import SessionLocal, engine  # noqa: E402
from backend.app.repositories import (  # noqa: E402
    customer_repository,
    model_repository,
    prediction_repository,
    segmentation_repository,
)
from backend.app.services import (  # noqa: E402
    dataset_service,
    retention_service,
    segmentation_service,
)
from backend.app.services.prediction_service import (  # noqa: E402
    _customer_orm_to_input_dict,
    _get_risk_cutoffs,
)
from ml.features import normalize_to_canonical_df  # noqa: E402
from ml.predict import assign_risk_band, compute_artifact_sha256  # noqa: E402
from ml.segment import compute_sha256 as compute_segment_sha256  # noqa: E402
from ml.segment import profile_clusters  # noqa: E402
from ml.train import train_and_compare_models  # noqa: E402

logger = logging.getLogger("churn_platform.bootstrap")


def _safe_download_file(url: str, dest: Path, max_bytes: int = 200 * 1024 * 1024) -> None:
    """Download an artifact or dataset from a configured HTTPS/HTTP URL with size guard."""
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported download URL scheme: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with httpx.stream("GET", url, timeout=60.0, follow_redirects=True) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65536):
                written += len(chunk)
                if written > max_bytes:
                    raise ValueError(f"Downloaded file exceeds limit of {max_bytes} bytes.")
                fh.write(chunk)


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract .tar.gz or .zip model bundles preventing path traversal."""
    resolved_dest = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    name_lower = archive_path.name.lower()
    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (resolved_dest / member.filename).resolve()
                if not target.is_relative_to(resolved_dest):
                    raise ValueError(f"Unsafe zip member path: {member.filename}")
            zf.extractall(resolved_dest)
        return
    if name_lower.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                target = (resolved_dest / member.name).resolve()
                if not target.is_relative_to(resolved_dest):
                    raise ValueError(f"Unsafe tar member path: {member.name}")
            tf.extractall(resolved_dest)
        return
    raise ValueError(f"Unsupported model bundle archive format: {archive_path.name}")


def _discover_model_dirs(model_dir: Path) -> list[Path]:
    """Return sorted model artifact directories containing metadata, metrics, and pipeline."""
    if not model_dir.is_dir():
        return []
    found: list[Path] = []
    for child in sorted(model_dir.iterdir()):
        if not child.is_dir():
            continue
        if (
            (child / "metadata.json").is_file()
            and (child / "metrics.json").is_file()
            and (child / "pipeline.joblib").is_file()
        ):
            found.append(child)
    return found


def _register_models_from_disk(db: Session, settings: Settings) -> int:
    """Verify SHA-256 and register pre-trained model directories into model_versions."""
    model_dirs = _discover_model_dirs(settings.model_dir)
    if not model_dirs:
        return 0

    candidates: list[dict[str, Any]] = []
    for mdir in model_dirs:
        meta = json.loads((mdir / "metadata.json").read_text(encoding="utf-8"))
        metrics_payload = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
        pipeline_path = mdir / "pipeline.joblib"
        expected_sha = str(meta.get("artifact_sha256", "")).strip()
        actual_sha = compute_artifact_sha256(pipeline_path)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 verification failed for {pipeline_path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
        candidates.append(
            {
                "name": str(meta["name"]),
                "algorithm": str(meta["algorithm"]),
                "version": str(meta["version"]),
                "artifact_path": pipeline_path.as_posix(),
                "artifact_sha256": actual_sha,
                "dataset_sha256": str(meta.get("dataset_sha256", "")),
                "params": dict(meta.get("params", {})),
                "metrics": metrics_payload,
                "threshold": Decimal(str(meta.get("threshold", 0.5))),
                "output_space": str(meta.get("output_space", "probability")),
                "is_selected": bool(metrics_payload.get("is_selected", False)),
            }
        )

    if not any(c["is_selected"] for c in candidates):
        candidates[0]["is_selected"] = True

    active_assigned = False
    for c in candidates:
        should_activate = bool(c["is_selected"]) and not active_assigned
        if should_activate:
            active_assigned = True
        db.add(
            ModelVersion(
                name=c["name"],
                algorithm=c["algorithm"],
                version=c["version"],
                artifact_path=c["artifact_path"],
                artifact_sha256=c["artifact_sha256"],
                dataset_sha256=c["dataset_sha256"],
                params=c["params"],
                metrics=c["metrics"],
                threshold=c["threshold"],
                output_space=c["output_space"],
                is_active=should_activate,
            )
        )
    db.commit()
    return len(candidates)


def _seed_baseline_predictions(db: Session, settings: Settings) -> int:
    """Populate initial honest baseline predictions from saved OOF and test parquets."""
    active = model_repository.get_active_model(db)
    if active is None:
        return 0
    artifact_dir = Path(str(active.artifact_path).replace("\\", "/")).parent
    oof_path = artifact_dir / "oof_predictions.parquet"
    test_path = artifact_dir / "test_predictions.parquet"
    if not oof_path.is_file() or not test_path.is_file():
        return 0

    oof_df = pd.read_parquet(oof_path)
    test_df = pd.read_parquet(test_path)
    combined = pd.concat([oof_df, test_df], ignore_index=True)

    medium_cutoff, high_cutoff = _get_risk_cutoffs(db, settings.config_dir, settings=settings)
    threshold = float(active.threshold)

    all_customers = customer_repository.fetch_all_customers_df(db)
    input_by_id: dict[str, dict[str, Any]] = {}
    for _, row in all_customers.iterrows():
        cid = str(row["customer_id"])
        input_by_id[cid] = {
            k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()
        }

    items: list[dict[str, Any]] = []
    for _, row in combined.iterrows():
        cid = str(row["customer_id"])
        prob = round(float(row["probability"]), 5)
        cust_input = input_by_id.get(cid)
        if cust_input is None:
            cust_obj = customer_repository.get_customer_by_id(db, cid)
            if cust_obj is None:
                continue
            cust_input = _customer_orm_to_input_dict(cust_obj)

        items.append(
            {
                "customer_id": cid,
                "input": cust_input,
                "probability": prob,
                "threshold": threshold,
                "predicted_churn": bool(prob >= threshold),
                "risk_band": assign_risk_band(
                    prob, medium_cutoff=medium_cutoff, high_cutoff=high_cutoff
                ),
            }
        )

    return prediction_repository.bulk_insert_baseline_predictions(
        db, model_version_id=active.id, items=items
    )


def _register_segmentation_from_disk(db: Session, settings: Settings) -> bool:
    """Register the newest verified precomputed segmentation artifacts into DB if present."""
    seg_root = settings.model_dir / "segments"
    if not seg_root.is_dir():
        return False

    seg_dirs = sorted(
        (
            d
            for d in seg_root.iterdir()
            if d.is_dir()
            and (d / "metadata.json").is_file()
            and (d / "assignments.parquet").is_file()
            and (d / "segmentation_pipeline.joblib").is_file()
        ),
        reverse=True,
    )
    if not seg_dirs:
        return False

    seg_dir = seg_dirs[0]
    meta = json.loads((seg_dir / "metadata.json").read_text(encoding="utf-8"))
    pipeline_path = seg_dir / "segmentation_pipeline.joblib"
    expected_sha = str(meta.get("artifact_sha256", "")).strip()
    if expected_sha and compute_segment_sha256(pipeline_path) != expected_sha:
        return False

    assign_df = pd.read_parquet(seg_dir / "assignments.parquet")
    customers_df = customer_repository.fetch_all_customers_df(db)
    if customers_df.empty:
        return False

    canonical = normalize_to_canonical_df(customers_df).reset_index(drop=True)
    merged = canonical.merge(
        assign_df[["customer_id", "cluster_no"]].rename(columns={"customer_id": "customerID"}),
        on="customerID",
        how="inner",
    )
    if merged.empty or len(merged) != len(canonical):
        return False

    preds_map: dict[str, float] = {}
    ids = merged["customerID"].astype(str).tolist()
    for start in range(0, len(ids), 500):
        batch_preds = prediction_repository.get_latest_predictions_by_customer_ids(
            db, ids[start : start + 500]
        )
        for cid, pred in batch_preds.items():
            preds_map[cid] = float(pred.probability)
    pred_series = merged["customerID"].map(preds_map) if preds_map else None

    labels = merged["cluster_no"].to_numpy(dtype=int)
    profiles = profile_clusters(merged, labels, predicted_probs=pred_series)

    segmentation_repository.save_segmentation_run(
        db,
        k=int(meta["k"]),
        features=list(meta["features"]),
        silhouette=float(meta["silhouette"]),
        artifact_path=pipeline_path.as_posix(),
        profiles=profiles,
        assignments=assign_df.to_dict(orient="records"),
    )
    return True


def bootstrap_database(db: Session, settings: Settings) -> dict[str, Any]:
    """Idempotently populate an empty database from validated CSV data and saved ML artifacts."""
    summary: dict[str, Any] = {
        "ingested_customers": 0,
        "registered_models": 0,
        "baseline_predictions": 0,
        "segmentation_initialized": False,
        "recommendations_created": 0,
    }

    customer_count = int(db.scalar(select(func.count(Customer.customer_id))) or 0)
    if customer_count == 0:
        data_url = os.getenv("BOOTSTRAP_DATA_URL", "").strip()
        if not settings.data_path.is_file() and data_url:
            _safe_download_file(data_url, settings.data_path)
        if settings.data_path.is_file():
            ingest_res = dataset_service.ingest_csv_to_database(
                db, csv_path=settings.data_path, config_dir=settings.config_dir
            )
            summary["ingested_customers"] = int(ingest_res.get("valid_rows", 0))
            customer_count = summary["ingested_customers"]

    model_count = int(db.scalar(select(func.count(ModelVersion.id))) or 0)
    if model_count == 0:
        if not _discover_model_dirs(settings.model_dir):
            bundle_url = os.getenv("BOOTSTRAP_MODEL_BUNDLE_URL", "").strip()
            if bundle_url:
                with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
                    tmp_bundle = Path(tmp.name)
                try:
                    _safe_download_file(bundle_url, tmp_bundle)
                    _safe_extract_archive(tmp_bundle, settings.model_dir)
                finally:
                    tmp_bundle.unlink(missing_ok=True)
            elif (
                os.getenv("BOOTSTRAP_TRAIN_IF_MISSING", "").strip().lower() == "true"
                and customer_count > 0
            ):
                df = customer_repository.fetch_all_customers_df(db)
                meta = customer_repository.get_app_setting(db, "dataset_metadata") or {}
                train_res = train_and_compare_models(
                    df=df,
                    artifact_root=settings.model_dir,
                    dataset_sha256=str(meta.get("sha256", "")),
                )
                for item in train_res["models"]:
                    db.add(
                        ModelVersion(
                            name=item["name"],
                            algorithm=item["model_key"],
                            version=item["version"],
                            artifact_path=item["artifact_path"],
                            artifact_sha256=item["artifact_sha256"],
                            dataset_sha256=item["dataset_sha256"],
                            params=item["params"],
                            metrics=item["metrics"],
                            threshold=Decimal(str(item["threshold"])),
                            output_space=item["output_space"],
                            is_active=bool(item["is_active"]),
                        )
                    )
                db.commit()
                summary["registered_models"] = len(train_res["models"])

        if summary["registered_models"] == 0:
            summary["registered_models"] = _register_models_from_disk(db, settings)

    pred_count = int(db.scalar(select(func.count(Prediction.id))) or 0)
    if pred_count == 0 and model_repository.get_active_model(db) is not None and customer_count > 0:
        summary["baseline_predictions"] = _seed_baseline_predictions(db, settings)

    seg_count = int(db.scalar(select(func.count(SegmentationRun.id))) or 0)
    if seg_count == 0 and customer_count > 0:
        registered = _register_segmentation_from_disk(db, settings)
        if not registered:
            segmentation_service.run_and_persist_segmentation(db, settings, k=None)
        summary["segmentation_initialized"] = True

    retention_service._ensure_rules_seeded(db, settings)
    rec_count = int(db.scalar(select(func.count(Recommendation.id))) or 0)
    pred_count = int(db.scalar(select(func.count(Prediction.id))) or 0)
    if rec_count == 0 and pred_count > 0 and model_repository.get_active_model(db) is not None:
        rec_res = retention_service.generate_and_persist_recommendations(db, settings)
        summary["recommendations_created"] = int(rec_res.get("recommendations_created", 0))

    return summary


def main() -> int:
    """CLI entrypoint to bootstrap an empty external database idempotently."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    settings = get_settings()
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        summary = bootstrap_database(db, settings)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
