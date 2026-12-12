from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any
from uuid import UUID

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.db.models import Customer, ModelVersion, Prediction
from backend.app.repositories import (
    customer_repository,
    explanation_repository,
    model_repository,
)
from backend.app.schemas.prediction import PredictionRequest
from backend.app.services import prediction_service
from ml.explain import (
    EXPLAINER_BY_ALGORITHM,
    SHAP_DISCLAIMER,
    build_shap_explainer,
    compute_global_shap_summary,
    explain_single_row,
    load_base_estimator,
    load_cached_global_shap,
    save_global_shap_artifacts,
)
from ml.features import normalize_to_canonical_df

logger = logging.getLogger("churn_platform.explain")

_BASE_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_EXPLAINER_CACHE: dict[tuple[str, str], tuple[Any, str, str, pd.DataFrame]] = {}
_GLOBAL_SHAP_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _resolve_model(db: Session, model_version: str | None = None) -> ModelVersion:
    if model_version is None:
        active = model_repository.get_active_model(db)
        if active is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No active churn model is registered. Train and activate a model first.",
            )
        return active

    all_models = model_repository.list_models(db)
    match = next((m for m in all_models if m.version == model_version), None)
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version '{model_version}' not found.",
        )
    return match


def _get_cached_base_estimator(model: ModelVersion) -> Any:
    key = (model.version, model.artifact_sha256)
    estimator = _BASE_MODEL_CACHE.get(key)
    if estimator is None:
        artifact_dir = Path(model.artifact_path).parent
        try:
            estimator = load_base_estimator(artifact_dir)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model explainability artifact is missing or failed verification.",
            ) from exc
        _BASE_MODEL_CACHE[key] = estimator
    return estimator


def _fetch_customers_subset_df(
    db: Session, customer_ids: list[str] | None = None, limit: int = 150
) -> pd.DataFrame:
    """Fetch only the requested customer slice from DB rather than scanning all rows."""
    stmt = select(Customer)
    if customer_ids:
        stmt = stmt.where(Customer.customer_id.in_(customer_ids))
    else:
        stmt = stmt.limit(limit)
    rows = list(db.scalars(stmt).all())
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "customer_id": r.customer_id,
                "gender": r.gender,
                "senior_citizen": int(bool(r.senior_citizen)),
                "partner": r.partner,
                "dependents": r.dependents,
                "tenure": int(r.tenure),
                "phone_service": r.phone_service,
                "multiple_lines": r.multiple_lines,
                "internet_service": r.internet_service,
                "online_security": r.online_security,
                "online_backup": r.online_backup,
                "device_protection": r.device_protection,
                "tech_support": r.tech_support,
                "streaming_tv": r.streaming_tv,
                "streaming_movies": r.streaming_movies,
                "contract": r.contract,
                "paperless_billing": r.paperless_billing,
                "payment_method": r.payment_method,
                "monthly_charges": float(r.monthly_charges),
                "total_charges": float(r.total_charges) if r.total_charges is not None else 0.0,
            }
            for r in rows
        ]
    )


def _select_sample_frames(
    db: Session,
    artifact_dir: Path,
    max_background: int = 150,
    max_test: int = 300,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load targeted training background and held-out test customer frames from DB and parquets."""
    t0 = time.perf_counter()
    oof_path = artifact_dir / "oof_predictions.parquet"
    test_path = artifact_dir / "test_predictions.parquet"

    if oof_path.is_file():
        oof_ids = pd.read_parquet(oof_path)["customer_id"].astype(str).head(max_background).tolist()
        bg_df = _fetch_customers_subset_df(db, customer_ids=oof_ids, limit=max_background)
        if bg_df.empty:
            bg_df = _fetch_customers_subset_df(db, limit=max_background)
    else:
        bg_df = _fetch_customers_subset_df(db, limit=max_background)

    if bg_df.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No customer records found in database to compute SHAP background.",
        )

    if test_path.is_file() and max_test > 0:
        test_ids = pd.read_parquet(test_path)["customer_id"].astype(str).head(max_test).tolist()
        test_df = _fetch_customers_subset_df(db, customer_ids=test_ids, limit=max_test)
        if test_df.empty:
            test_df = _fetch_customers_subset_df(db, limit=max_test)
    elif max_test > 0:
        test_df = _fetch_customers_subset_df(db, limit=max_test)
    else:
        test_df = bg_df.head(1)

    logger.info("Loaded SHAP sample frames in %.1f ms", (time.perf_counter() - t0) * 1000)
    return bg_df, test_df


def _get_cached_explainer(
    db: Session, model: ModelVersion
) -> tuple[Any, str, str, pd.DataFrame]:
    """Return cached (explainer, explainer_name, output_space, background_df) per model version."""
    key = (model.version, model.artifact_sha256)
    cached = _EXPLAINER_CACHE.get(key)
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    base_pipe = _get_cached_base_estimator(model)
    bg_df, _ = _select_sample_frames(
        db, Path(model.artifact_path).parent, max_background=150, max_test=0
    )
    explainer, explainer_name, output_space = build_shap_explainer(
        base_pipeline=base_pipe,
        algorithm=model.algorithm,
        background_df=bg_df,
    )
    bundle = (explainer, explainer_name, output_space, bg_df)
    _EXPLAINER_CACHE[key] = bundle
    logger.info(
        "Initialized %s for %s in %.1f ms",
        explainer_name,
        model.version,
        (time.perf_counter() - t0) * 1000,
    )
    return bundle


def get_global_explanation(
    db: Session,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Return cached or freshly computed global SHAP importance, beeswarm, and dependence data."""
    model = _resolve_model(db, model_version=model_version)
    cache_key = (model.version, model.artifact_sha256)
    mem_cached = _GLOBAL_SHAP_CACHE.get(cache_key)
    if mem_cached is not None:
        return mem_cached

    artifact_dir = Path(model.artifact_path).parent
    cached = load_cached_global_shap(artifact_dir)
    if cached is not None:
        payload = {
            "model_version": model.version,
            "algorithm": model.algorithm,
            **cached,
        }
        _GLOBAL_SHAP_CACHE[cache_key] = payload
        return payload

    t0 = time.perf_counter()
    base_pipe = _get_cached_base_estimator(model)
    bg_df, test_df = _select_sample_frames(db, artifact_dir)
    summary = compute_global_shap_summary(
        base_pipeline=base_pipe,
        algorithm=model.algorithm,
        sample_df=test_df,
        background_df=bg_df,
    )
    save_global_shap_artifacts(artifact_dir, summary)
    logger.info(
        "Computed global SHAP summary for %s in %.1f ms",
        model.version,
        (time.perf_counter() - t0) * 1000,
    )

    payload = {
        "model_version": model.version,
        "algorithm": model.algorithm,
        **summary,
    }
    _GLOBAL_SHAP_CACHE[cache_key] = payload
    return payload


def _build_local_response_from_cached(
    prediction: Prediction,
    model: ModelVersion,
    base_value: float,
    output_space: str,
    contributions: list[dict[str, Any]],
    *,
    cached: bool,
    uncalibrated_probability: float | None = None,
    raw_model_output: float | None = None,
) -> dict[str, Any]:
    explainer_name, _ = EXPLAINER_BY_ALGORITHM.get(model.algorithm, ("TreeExplainer", output_space))
    ordered = sorted(contributions, key=lambda c: abs(float(c["shap_value"])), reverse=True)
    top_increasing = [c for c in ordered if float(c["shap_value"]) > 0][:5]
    top_decreasing = [c for c in ordered if float(c["shap_value"]) < 0][:5]
    plain = [str(c.get("sentence", "")) for c in ordered[:6] if c.get("sentence")]

    return {
        "prediction_id": prediction.id,
        "customer_id": prediction.customer_id,
        "model_version": model.version,
        "algorithm": model.algorithm,
        "explainer_type": explainer_name,
        "output_space": output_space,
        "base_value": float(base_value),
        "probability": float(prediction.probability),
        "predicted_churn": bool(prediction.predicted_churn),
        "risk_band": prediction.risk_band,
        "threshold": float(prediction.threshold),
        "uncalibrated_probability": uncalibrated_probability,
        "raw_model_output": raw_model_output,
        "contributions": ordered,
        "top_increasing": top_increasing,
        "top_decreasing": top_decreasing,
        "plain_language_factors": plain,
        "disclaimer": SHAP_DISCLAIMER,
        "cached": cached,
    }


def get_prediction_explanation(db: Session, prediction_id: UUID) -> dict[str, Any]:
    """Compute or retrieve cached local SHAP explanation for a stored prediction."""
    prediction = explanation_repository.get_prediction_by_id(db, prediction_id)
    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction '{prediction_id}' not found.",
        )

    model = model_repository.get_model_by_id(db, prediction.model_version_id)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Associated model version for this prediction no longer exists.",
        )

    cached_row = explanation_repository.get_explanation_by_prediction_id(db, prediction.id)
    if cached_row is not None:
        return _build_local_response_from_cached(
            prediction=prediction,
            model=model,
            base_value=cached_row.base_value,
            output_space=cached_row.output_space,
            contributions=list(cached_row.contributions),
            cached=True,
        )

    base_pipe = _get_cached_base_estimator(model)
    explainer, explainer_name, output_space, bg_df = _get_cached_explainer(db, model)
    row_df = normalize_to_canonical_df(pd.DataFrame([dict(prediction.input)]))

    t0 = time.perf_counter()
    explained = explain_single_row(
        base_pipeline=base_pipe,
        algorithm=model.algorithm,
        row_df=row_df,
        background_df=bg_df,
        precomputed_explainer=(explainer, explainer_name, output_space),
    )
    logger.info(
        "Computed local SHAP for prediction %s in %.1f ms",
        prediction.id,
        (time.perf_counter() - t0) * 1000,
    )
    explanation_repository.save_explanation(
        db,
        prediction_id=prediction.id,
        base_value=explained["base_value"],
        output_space=explained["output_space"],
        contributions=explained["contributions"],
    )

    return _build_local_response_from_cached(
        prediction=prediction,
        model=model,
        base_value=explained["base_value"],
        output_space=explained["output_space"],
        contributions=explained["contributions"],
        cached=False,
        uncalibrated_probability=explained["uncalibrated_probability"],
        raw_model_output=explained["raw_model_output"],
    )


def get_customer_explanation(
    db: Session,
    customer_id: str,
    settings: Settings,
) -> dict[str, Any]:
    """Explain an existing customer's latest prediction under the active model (scoring if needed)."""
    cleaned_id = customer_id.strip()
    customer = customer_repository.get_customer_by_id(db, cleaned_id)
    if customer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer '{cleaned_id}' not found.",
        )

    active_model = _resolve_model(db, model_version=None)
    latest_pred = explanation_repository.get_latest_prediction_for_customer_model(
        db, customer_id=customer.customer_id, model_version_id=active_model.id
    )
    if latest_pred is None:
        scored = prediction_service.score_single_customer(
            db,
            PredictionRequest(customer_id=customer.customer_id),
            settings,
        )
        pred_id = scored["prediction_id"]
    else:
        pred_id = latest_pred.id

    return get_prediction_explanation(db, pred_id)
