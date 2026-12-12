from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RiskThresholdsSchema(BaseModel):
    """Configurable probability cut-offs separating Low, Medium, and High risk categories."""

    model_config = ConfigDict(extra="forbid")
    medium_cutoff: float = Field(..., gt=0.0, lt=1.0)
    high_cutoff: float = Field(..., gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_order(self) -> "RiskThresholdsSchema":
        """Ensure medium threshold sits strictly below high threshold."""
        if self.medium_cutoff >= self.high_cutoff:
            raise ValueError("medium_cutoff must be strictly less than high_cutoff.")
        return self


class GenerateRecommendationsRequest(BaseModel):
    """Request payload to generate recommendations for one prediction or all eligible customers."""

    model_config = ConfigDict(extra="forbid")
    prediction_id: UUID | None = None
    include_historical_churned: bool = False


class UpdateRecommendationRequest(BaseModel):
    """Workflow status/owner/notes update for a persisted retention recommendation."""

    model_config = ConfigDict(extra="forbid")
    status: str = Field(..., min_length=1, max_length=32)
    owner: str | None = Field(default=None, max_length=100)
    notes: str | None = Field(default=None, max_length=2000)


class RecommendationActionItem(BaseModel):
    """Single rule-based retention recommendation linked to a customer prediction."""

    id: UUID
    prediction_id: UUID
    customer_id: str | None = None
    rule_id: UUID
    rule_code: str
    rule_name: str
    action: str
    channel: str
    rule_priority: int
    status: str
    owner: str | None = None
    notes: str | None = None
    reason: str
    probability: float
    risk_band: str
    risk_label: str
    monthly_charges: float
    priority_score: float
    tenure: int | None = None
    contract: str | None = None
    internet_service: str | None = None
    segment_name: str | None = None
    human_followup_recommended: bool = False
    created_at: datetime
    updated_at: datetime


class CustomerQueueGroup(BaseModel):
    """Customer-centric entry in the prioritized retention work queue."""

    customer_id: str | None = None
    prediction_id: UUID
    probability: float
    risk_band: str
    risk_label: str
    monthly_charges: float
    priority_score: float
    tenure: int | None = None
    contract: str | None = None
    internet_service: str | None = None
    payment_method: str | None = None
    addon_count: int = 0
    segment_name: str | None = None
    human_followup_recommended: bool = False
    actions: list[RecommendationActionItem]


class RecommendationQueueResponse(BaseModel):
    """Paged, prioritized retention work queue with operational summary metrics."""

    queued_customers: int
    total_actions: int
    high_risk_customers: int
    medium_risk_customers: int
    monthly_revenue_in_scope: float
    page: int
    page_size: int
    total_pages: int
    items: list[RecommendationActionItem]
    customer_groups: list[CustomerQueueGroup]
    rule_counts: dict[str, int]
    status_counts: dict[str, int]
    channel_counts: dict[str, int]
    thresholds: RiskThresholdsSchema
    disclaimer: str


class GenerateRecommendationsResponse(BaseModel):
    """Summary returned after running the retention recommendation engine."""

    evaluated_predictions: int
    eligible_risk_predictions: int
    recommendations_created: int
    low_risk_skipped: int
    thresholds: RiskThresholdsSchema
    disclaimer: str


class CustomerRecommendationsResponse(BaseModel):
    """Detailed risk classification, segment, SHAP summary, and actions for one customer."""

    customer_id: str
    prediction_id: UUID
    probability: float
    risk_band: str
    risk_label: str
    monthly_charges: float
    priority_score: float
    tenure: int
    contract: str
    internet_service: str
    payment_method: str
    addon_count: int
    segment_name: str | None = None
    human_followup_recommended: bool
    top_positive_drivers: list[dict[str, Any]]
    actions: list[RecommendationActionItem]
    thresholds: RiskThresholdsSchema
    disclaimer: str


class RetentionRuleItem(BaseModel):
    """Configured retention rule metadata and attribute conditions."""

    id: UUID
    code: str
    name: str
    driver: str | None = None
    risk_bands: list[str]
    conditions: list[dict[str, Any]]
    action: str
    channel: str
    priority: int
    enabled: bool


class RetentionRulesListResponse(BaseModel):
    """List of configured retention rules."""

    rules: list[RetentionRuleItem]
