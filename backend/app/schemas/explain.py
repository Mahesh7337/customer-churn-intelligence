from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel


class FeatureContribution(BaseModel):
    """Signed SHAP attribution for a single grouped customer feature."""

    feature: str
    label: str
    value: Any = None
    shap_value: float
    direction: str
    sentence: str


class GlobalImportanceItem(BaseModel):
    """Global feature importance and directional impact summary."""

    feature: str
    label: str
    mean_abs_shap: float
    mean_shap: float
    std_shap: float
    mean_positive_impact: float
    mean_negative_impact: float


class GlobalExplainResponse(BaseModel):
    """Response payload for global SHAP summary, beeswarm, and dependence plots."""

    model_version: str
    algorithm: str
    explainer_type: str
    output_space: str
    base_value: float
    sample_size: int
    importance: list[GlobalImportanceItem]
    beeswarm_points: list[dict[str, Any]]
    dependence: dict[str, Any]
    disclaimer: str


class LocalExplainResponse(BaseModel):
    """Response payload for an individual customer's or prediction's SHAP explanation."""

    prediction_id: UUID
    customer_id: str | None = None
    model_version: str
    algorithm: str
    explainer_type: str
    output_space: str
    base_value: float
    probability: float
    predicted_churn: bool
    risk_band: str
    threshold: float
    uncalibrated_probability: float | None = None
    raw_model_output: float | None = None
    contributions: list[FeatureContribution]
    top_increasing: list[FeatureContribution]
    top_decreasing: list[FeatureContribution]
    plain_language_factors: list[str]
    disclaimer: str
    cached: bool = False
