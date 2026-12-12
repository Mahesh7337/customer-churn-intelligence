from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel


class ModelVersionSummary(BaseModel):
    """Registered model version summary and headline metrics."""

    id: UUID
    name: str
    algorithm: str
    version: str
    threshold: float
    output_space: str
    is_active: bool
    params: dict[str, Any]
    cv_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    training_seconds: float | None = None
    is_selected: bool = False
    selection_reason: str | None = None
    created_at: datetime


class ModelListResponse(BaseModel):
    """List of all registered trained models."""

    models: list[ModelVersionSummary]
    active_model_id: UUID | None = None
    active_version: str | None = None


class ModelEvaluationResponse(BaseModel):
    """Detailed evaluation metrics, curves, comparison table, and fairness checks for one model."""

    id: UUID
    name: str
    algorithm: str
    version: str
    is_active: bool
    is_selected: bool
    selection_reason: str | None = None
    default_threshold: float
    evaluated_threshold: float
    train_rows: int
    test_rows: int
    cv_folds: int
    training_seconds: float | None = None
    cv_metrics: dict[str, Any]
    oof_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    group_metrics: dict[str, Any]
    majority_baseline: dict[str, Any]
    comparison_table: list[dict[str, Any]]
