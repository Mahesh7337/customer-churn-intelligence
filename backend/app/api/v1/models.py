from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.core.security import require_admin_key, require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.model import (
    ModelEvaluationResponse,
    ModelListResponse,
    ModelVersionSummary,
)
from backend.app.services import model_service

router = APIRouter()


@router.get(
    "/models",
    response_model=ModelListResponse,
    dependencies=[Depends(require_api_key)],
)
def list_registered_models(db: Session = Depends(get_db)) -> ModelListResponse:
    """Return all registered model versions with CV and held-out test metrics."""
    return ModelListResponse(**model_service.list_models_payload(db))


@router.get(
    "/models/{model_id}/evaluation",
    response_model=ModelEvaluationResponse,
    dependencies=[Depends(require_api_key)],
)
def get_model_evaluation(
    model_id: UUID,
    threshold: Optional[float] = Query(default=None, ge=0.01, le=0.99),
    db: Session = Depends(get_db),
) -> ModelEvaluationResponse:
    """Return full curves, confusion matrix, classification report, and comparison table."""
    return ModelEvaluationResponse(
        **model_service.get_model_evaluation_payload(
            db, model_id=model_id, threshold_override=threshold
        )
    )


@router.post(
    "/models/{model_id}/activate",
    response_model=ModelVersionSummary,
    dependencies=[Depends(require_admin_key)],
)
def activate_model_version(
    model_id: UUID,
    db: Session = Depends(get_db),
) -> ModelVersionSummary:
    """Activate a trained model version for serving (admin API key required)."""
    return ModelVersionSummary(**model_service.activate_model_payload(db, model_id=model_id))
