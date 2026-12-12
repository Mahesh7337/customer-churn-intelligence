from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

import pandas as pd
import yaml
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.db.models import Customer, ModelVersion
from backend.app.repositories import customer_repository, model_repository, prediction_repository
from backend.app.schemas.prediction import PredictionRequest
from ml.data import DatasetValidationError, load_and_validate_csv, load_features_config
from ml.predict import ArtifactIntegrityError, load_verified_pipeline, predict_dataframe

MAX_BATCH_BYTES = 5 * 1024 * 1024
MAX_BATCH_ROWS = 10_000

_PIPELINE_CACHE: dict[tuple[str, str], Any] = {}


def _get_risk_cutoffs(
    db: Session,
    config_dir: Path,
    settings: Settings | None = None,
) -> tuple[float, float]:
    defaults = customer_repository.get_app_setting(db, "platform_defaults")
    if defaults and "risk_bands" in defaults:
        bands = defaults["risk_bands"]
        return float(bands.get("medium_cutoff", 0.30)), float(bands.get("high_cutoff", 0.60))

    if settings is not None:
        return float(settings.risk_medium_cutoff), float(settings.risk_high_cutoff)

    cfg_file = config_dir / "config.yaml"
    if cfg_file.is_file():
        with cfg_file.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    else:
        cfg = {}
    bands = cfg.get("risk_bands", {})
    return float(bands.get("medium_cutoff", 0.30)), float(bands.get("high_cutoff", 0.60))


def _load_active_model_and_pipeline(db: Session) -> tuple[ModelVersion, Any]:
    active = model_repository.get_active_model(db)
    if active is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No active churn model is registered. Train and activate a model first.",
        )
    cache_key = (active.version, active.artifact_sha256)
    pipeline = _PIPELINE_CACHE.get(cache_key)
    if pipeline is None:
        try:
            pipeline = load_verified_pipeline(
                Path(active.artifact_path), expected_sha256=active.artifact_sha256
            )
        except ArtifactIntegrityError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Active churn model artifact is missing or failed integrity verification.",
            ) from exc
        _PIPELINE_CACHE[cache_key] = pipeline
    return active, pipeline


def _customer_orm_to_input_dict(customer: Customer) -> dict[str, Any]:
    return {
        "customer_id": customer.customer_id,
        "tenure": int(customer.tenure),
        "phone_service": customer.phone_service,
        "multiple_lines": customer.multiple_lines,
        "internet_service": customer.internet_service,
        "online_security": customer.online_security,
        "online_backup": customer.online_backup,
        "device_protection": customer.device_protection,
        "tech_support": customer.tech_support,
        "streaming_tv": customer.streaming_tv,
        "streaming_movies": customer.streaming_movies,
        "partner": customer.partner,
        "dependents": customer.dependents,
        "contract": customer.contract,
        "paperless_billing": customer.paperless_billing,
        "payment_method": customer.payment_method,
        "monthly_charges": float(customer.monthly_charges),
        "total_charges": (
            float(customer.total_charges) if customer.total_charges is not None else None
        ),
    }


def score_single_customer(
    db: Session,
    request_data: PredictionRequest,
    settings: Settings,
) -> dict[str, Any]:
    """Score one customer via the active verified pipeline and persist the prediction audit row."""
    active_model, pipeline = _load_active_model_and_pipeline(db)
    medium_cutoff, high_cutoff = _get_risk_cutoffs(db, settings.config_dir, settings=settings)

    linked_customer_id: str | None = None
    if request_data.customer_id is not None and request_data.tenure is None:
        customer = customer_repository.get_customer_by_id(db, request_data.customer_id)
        if customer is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Customer '{request_data.customer_id}' not found.",
            )
        input_dict = _customer_orm_to_input_dict(customer)
        linked_customer_id = customer.customer_id
    else:
        if request_data.customer_id is not None:
            existing = customer_repository.get_customer_by_id(db, request_data.customer_id)
            if existing is not None:
                linked_customer_id = existing.customer_id
        input_dict = request_data.model_dump()
        if input_dict.get("total_charges") is None and input_dict.get("tenure") == 0:
            input_dict["total_charges"] = 0.0

    threshold = float(active_model.threshold)
    scored = predict_dataframe(
        pipeline=pipeline,
        df=pd.DataFrame([input_dict]),
        threshold=threshold,
        medium_cutoff=medium_cutoff,
        high_cutoff=high_cutoff,
    )[0]

    record = prediction_repository.create_prediction(
        db,
        customer_id=linked_customer_id,
        model_version_id=active_model.id,
        batch_id=None,
        source="single",
        input_payload=input_dict,
        probability=scored["probability"],
        threshold=threshold,
        predicted_churn=scored["predicted_churn"],
        risk_band=scored["risk_band"],
    )

    return {
        "prediction_id": record.id,
        "customer_id": linked_customer_id or request_data.customer_id,
        "probability": float(record.probability),
        "predicted_churn": bool(record.predicted_churn),
        "risk_band": record.risk_band,
        "threshold": float(record.threshold),
        "model_version": active_model.version,
        "created_at": record.created_at,
    }


def score_batch_csv(
    db: Session,
    filename: str,
    content_bytes: bytes,
    settings: Settings,
) -> dict[str, Any]:
    """Validate and score a batch CSV upload using the active verified pipeline."""
    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are accepted for batch prediction.",
        )
    if not content_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty.",
        )
    if len(content_bytes) > MAX_BATCH_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Batch CSV exceeds the 5 MB limit.",
        )
    try:
        content_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch file must be UTF-8 encoded text CSV.",
        ) from exc

    active_model, pipeline = _load_active_model_and_pipeline(db)
    medium_cutoff, high_cutoff = _get_risk_cutoffs(db, settings.config_dir, settings=settings)
    threshold = float(active_model.threshold)
    features_cfg = load_features_config(settings.config_dir / "features.yaml")

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(content_bytes)
        tmp_path = Path(tmp.name)

    try:
        validated = load_and_validate_csv(
            tmp_path,
            features_config=features_cfg,
            require_target=False,
            for_scoring=True,
        )
    except DatasetValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    if validated.total_rows > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Batch CSV exceeds maximum {MAX_BATCH_ROWS:,} rows.",
        )

    scored_items: list[dict[str, Any]] = []
    if validated.records:
        score_df = pd.DataFrame(validated.records)
        preds = predict_dataframe(
            pipeline=pipeline,
            df=score_df,
            threshold=threshold,
            medium_cutoff=medium_cutoff,
            high_cutoff=high_cutoff,
        )
        for raw_row, pred in zip(validated.records, preds):
            cid = raw_row.get("customer_id")
            existing_cust = customer_repository.get_customer_by_id(db, cid) if cid else None
            scored_items.append(
                {
                    "customer_id": existing_cust.customer_id if existing_cust else None,
                    "display_customer_id": cid,
                    "input": raw_row,
                    "probability": pred["probability"],
                    "threshold": threshold,
                    "predicted_churn": pred["predicted_churn"],
                    "risk_band": pred["risk_band"],
                }
            )

    batch, created_preds = prediction_repository.create_batch_with_predictions(
        db,
        filename=Path(filename).name,
        total_rows=validated.total_rows,
        scored_rows=len(scored_items),
        rejected_rows=validated.rejected_rows,
        errors=[err.to_dict() for err in validated.errors],
        model_version_id=active_model.id,
        prediction_items=scored_items,
    )

    results = [
        {
            "prediction_id": pred_row.id,
            "customer_id": item["display_customer_id"],
            "probability": float(pred_row.probability),
            "predicted_churn": bool(pred_row.predicted_churn),
            "risk_band": pred_row.risk_band,
        }
        for item, pred_row in zip(scored_items, created_preds)
    ]

    return {
        "batch_id": batch.id,
        "filename": batch.filename,
        "total_rows": batch.total_rows,
        "scored_rows": batch.scored_rows,
        "rejected_rows": batch.rejected_rows,
        "errors": batch.errors,
        "results": results,
        "model_version": active_model.version,
        "threshold": threshold,
        "created_at": batch.created_at,
    }


def get_prediction_history_payload(
    db: Session,
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    risk_band: str | None = None,
    predicted_churn: bool | None = None,
    model_version: str | None = None,
    source: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 25,
) -> dict[str, Any]:
    """Return paginated prediction history, KPIs, and chart distributions."""
    return prediction_repository.query_prediction_history(
        db,
        date_from=date_from,
        date_to=date_to,
        risk_band=risk_band,
        predicted_churn=predicted_churn,
        model_version=model_version,
        source=source,
        search=search,
        page=page,
        page_size=page_size,
        export_all=False,
    )


def export_prediction_history_payload(
    db: Session,
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    risk_band: str | None = None,
    predicted_churn: bool | None = None,
    model_version: str | None = None,
    source: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """Return all matching filtered prediction history records for CSV export."""
    res = prediction_repository.query_prediction_history(
        db,
        date_from=date_from,
        date_to=date_to,
        risk_band=risk_band,
        predicted_churn=predicted_churn,
        model_version=model_version,
        source=source,
        search=search,
        export_all=True,
    )
    return list(res["items"])


def get_prediction_detail_payload(db: Session, prediction_id: UUID) -> dict[str, Any]:
    """Return detailed prediction record including customer info, SHAP, and recommendations."""
    detail = prediction_repository.get_prediction_detail_with_context(db, prediction_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction '{prediction_id}' was not found.",
        )
    return detail
