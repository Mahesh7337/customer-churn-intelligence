from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import require_admin_key, require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.retention import (
    CustomerRecommendationsResponse,
    GenerateRecommendationsRequest,
    GenerateRecommendationsResponse,
    RecommendationActionItem,
    RecommendationQueueResponse,
    RetentionRuleItem,
    RetentionRulesListResponse,
    RiskThresholdsSchema,
    UpdateRecommendationRequest,
)
from backend.app.services import retention_service

router = APIRouter()


class ToggleRuleRequest(BaseModel):
    """Admin request body to enable or disable a retention rule."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool


@router.post(
    "/recommendations/generate",
    response_model=GenerateRecommendationsResponse,
    dependencies=[Depends(require_api_key)],
)
def generate_recommendations(
    payload: GenerateRecommendationsRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> GenerateRecommendationsResponse:
    """Evaluate configured retention rules against scored predictions and persist actions."""
    req = payload or GenerateRecommendationsRequest()
    result = retention_service.generate_and_persist_recommendations(
        db,
        settings,
        prediction_id=req.prediction_id,
        include_historical_churned=req.include_historical_churned,
    )
    return GenerateRecommendationsResponse(**result)


@router.get(
    "/recommendations",
    response_model=RecommendationQueueResponse,
    dependencies=[Depends(require_api_key)],
)
def list_recommendation_queue(
    risk_band: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    channel: Optional[str] = Query(default=None),
    rule_code: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> RecommendationQueueResponse:
    """Return prioritized retention work queue ordered by expected revenue at risk."""
    result = retention_service.get_retention_queue_payload(
        db,
        settings,
        risk_band=risk_band,
        status_filter=status,
        channel=channel,
        rule_code=rule_code,
        search=search,
        page=page,
        page_size=page_size,
    )
    return RecommendationQueueResponse(**result)


@router.get(
    "/recommendations/thresholds",
    response_model=RiskThresholdsSchema,
    dependencies=[Depends(require_api_key)],
)
def get_risk_thresholds(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> RiskThresholdsSchema:
    """Return current Medium and High churn risk classification cut-offs."""
    return RiskThresholdsSchema(**retention_service.get_risk_thresholds_payload(db, settings))


@router.put(
    "/recommendations/thresholds",
    response_model=RiskThresholdsSchema,
    dependencies=[Depends(require_admin_key)],
)
def update_risk_thresholds(
    payload: RiskThresholdsSchema,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> RiskThresholdsSchema:
    """Update Medium and High risk cut-offs and sync existing prediction risk labels."""
    updated = retention_service.update_risk_thresholds_payload(
        db,
        settings,
        medium_cutoff=payload.medium_cutoff,
        high_cutoff=payload.high_cutoff,
    )
    return RiskThresholdsSchema(**updated)


@router.get(
    "/recommendations/customer/{customer_id}",
    response_model=CustomerRecommendationsResponse,
    dependencies=[Depends(require_api_key)],
)
def get_customer_recommendations(
    customer_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> CustomerRecommendationsResponse:
    """Inspect churn risk band, priority score, SHAP drivers, and ranked retention actions."""
    result = retention_service.get_customer_recommendations_payload(db, settings, customer_id)
    return CustomerRecommendationsResponse(**result)


@router.patch(
    "/recommendations/{recommendation_id}",
    response_model=RecommendationActionItem,
    dependencies=[Depends(require_api_key)],
)
def update_recommendation(
    recommendation_id: UUID,
    payload: UpdateRecommendationRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> RecommendationActionItem:
    """Update recommendation workflow status, assigned owner, or operator notes."""
    result = retention_service.update_recommendation_status(
        db,
        settings,
        recommendation_id,
        new_status=payload.status,
        owner=payload.owner,
        notes=payload.notes,
    )
    return RecommendationActionItem(**result)


@router.get(
    "/rules",
    response_model=RetentionRulesListResponse,
    dependencies=[Depends(require_api_key)],
)
def list_rules(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> RetentionRulesListResponse:
    """Return configured retention rules and their conditions."""
    return RetentionRulesListResponse(**retention_service.list_configured_rules_payload(db, settings))


@router.patch(
    "/rules/{rule_id}",
    response_model=RetentionRuleItem,
    dependencies=[Depends(require_admin_key)],
)
def toggle_rule(
    rule_id: UUID,
    payload: ToggleRuleRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> RetentionRuleItem:
    """Enable or disable a retention rule cleanly."""
    return RetentionRuleItem(
        **retention_service.update_rule_toggle(db, settings, rule_id, enabled=payload.enabled)
    )
