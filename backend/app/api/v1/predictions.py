from datetime import date
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.explain import LocalExplainResponse
from backend.app.schemas.prediction import (
    BatchPredictionResponse,
    PredictionDetailResponse,
    PredictionHistoryItem,
    PredictionHistoryResponse,
    PredictionRequest,
    PredictionResponse,
)
from backend.app.services import explain_service, prediction_service

router = APIRouter()


@router.get(
    "/predictions/history",
    response_model=PredictionHistoryResponse,
    dependencies=[Depends(require_api_key)],
)
def get_prediction_history(
    date_from: Optional[date] = Query(default=None),
    date_to: Optional[date] = Query(default=None),
    risk_band: Optional[str] = Query(default=None),
    predicted_churn: Optional[bool] = Query(default=None),
    model_version: Optional[str] = Query(default=None),
    source: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
) -> PredictionHistoryResponse:
    """Return filtered, paginated prediction audit history with real aggregate metrics and charts."""
    payload = prediction_service.get_prediction_history_payload(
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
    )
    return PredictionHistoryResponse(**payload)


@router.get(
    "/predictions/history/export",
    response_model=list[PredictionHistoryItem],
    dependencies=[Depends(require_api_key)],
)
def export_prediction_history(
    date_from: Optional[date] = Query(default=None),
    date_to: Optional[date] = Query(default=None),
    risk_band: Optional[str] = Query(default=None),
    predicted_churn: Optional[bool] = Query(default=None),
    model_version: Optional[str] = Query(default=None),
    source: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> list[PredictionHistoryItem]:
    """Return all filtered prediction history items for CSV export."""
    rows = prediction_service.export_prediction_history_payload(
        db,
        date_from=date_from,
        date_to=date_to,
        risk_band=risk_band,
        predicted_churn=predicted_churn,
        model_version=model_version,
        source=source,
        search=search,
    )
    return [PredictionHistoryItem(**row) for row in rows]


@router.post(
    "/predictions",
    response_model=PredictionResponse,
    dependencies=[Depends(require_api_key)],
)
def create_prediction(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> PredictionResponse:
    """Predict churn probability and risk band for a single customer."""
    result = prediction_service.score_single_customer(db, payload, settings)
    return PredictionResponse(**result)


@router.post(
    "/predictions/batch",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(require_api_key)],
)
async def create_batch_prediction(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> BatchPredictionResponse:
    """Score a batch CSV upload (max 5 MB and 10,000 rows) via the active model."""
    content = await file.read()
    result = prediction_service.score_batch_csv(
        db=db,
        filename=file.filename or "batch.csv",
        content_bytes=content,
        settings=settings,
    )
    return BatchPredictionResponse(**result)


@router.get(
    "/predictions/{prediction_id}",
    response_model=PredictionDetailResponse,
    dependencies=[Depends(require_api_key)],
)
def get_prediction_detail(
    prediction_id: UUID,
    db: Session = Depends(get_db),
) -> PredictionDetailResponse:
    """Return detailed prediction record, customer attributes, SHAP, and retention actions."""
    return PredictionDetailResponse(
        **prediction_service.get_prediction_detail_payload(db, prediction_id=prediction_id)
    )


@router.get(
    "/predictions/{prediction_id}/explanation",
    response_model=LocalExplainResponse,
    dependencies=[Depends(require_api_key)],
)
def get_prediction_explanation(
    prediction_id: UUID,
    db: Session = Depends(get_db),
) -> LocalExplainResponse:
    """Return cached or computed SHAP contributions for a specific prediction UUID."""
    payload = explain_service.get_prediction_explanation(db, prediction_id=prediction_id)
    return LocalExplainResponse(**payload)
