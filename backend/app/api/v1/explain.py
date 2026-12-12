from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.explain import GlobalExplainResponse, LocalExplainResponse
from backend.app.services import explain_service

router = APIRouter()


@router.get(
    "/explain/global",
    response_model=GlobalExplainResponse,
    dependencies=[Depends(require_api_key)],
)
def get_global_shap(
    model_version: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> GlobalExplainResponse:
    """Return global SHAP feature importance, beeswarm points, and dependence data."""
    payload = explain_service.get_global_explanation(db, model_version=model_version)
    return GlobalExplainResponse(**payload)


@router.get(
    "/explain/customer/{customer_id}",
    response_model=LocalExplainResponse,
    dependencies=[Depends(require_api_key)],
)
def get_customer_shap(
    customer_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> LocalExplainResponse:
    """Return local SHAP explanation for an individual customer's prediction."""
    payload = explain_service.get_customer_explanation(db, customer_id=customer_id, settings=settings)
    return LocalExplainResponse(**payload)
