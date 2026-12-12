from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ModelArtifactStatus(BaseModel):
    """Active model metadata and on-disk artifact verification state."""

    has_active_model: bool
    name: str | None = None
    version: str | None = None
    algorithm: str | None = None
    trained_at: datetime | None = None
    training_dataset_sha256: str | None = None
    train_rows: int = 0
    test_rows: int = 0
    cv_folds: int = 0
    threshold: float | None = None
    calibration_method: str | None = None
    artifact_exists: bool = False
    checksum_valid: bool = False
    status: str = "unavailable"
    status_message: str


class MonitoringPerformanceSummary(BaseModel):
    """Distinct CV, out-of-fold validation, and held-out test metrics from saved evaluation."""

    available: bool
    cv_metrics: dict[str, Any] = {}
    oof_metrics: dict[str, Any] = {}
    test_metrics: dict[str, Any] = {}


class PredictionMonitoringSummary(BaseModel):
    """Operational telemetry computed strictly from stored prediction logs."""

    total_predictions: int
    live_predictions_count: int
    baseline_predictions_count: int
    avg_probability: float | None = None
    risk_distribution: list[dict[str, Any]] = []
    daily_trend: list[dict[str, Any]] = []
    volume_by_model_version: list[dict[str, Any]] = []


class DataQualityMonitoringSummary(BaseModel):
    """Dataset and batch-ingestion quality counts computed from real DB records."""

    dataset_loaded: bool
    total_customers: int
    missing_values_total: int
    missing_by_column: dict[str, int] = {}
    duplicate_customer_ids: int = 0
    batch_total_rows: int = 0
    batch_rejected_rows: int = 0
    validation_status: str


class DriftMonitoringSummary(BaseModel):
    """Feature and prediction probability drift status vs training baseline_stats.json."""

    available: bool
    reason: str | None = None
    sample_size: int = 0
    min_sample_size: int = 100
    overall_status: str = "unavailable"
    score_psi: float | None = None
    score_status: str | None = None
    features_drifting: int = 0
    feature_drift: list[dict[str, Any]] = []
    score_comparison: list[dict[str, Any]] = []


class MonitoringAlertItem(BaseModel):
    """Factual monitoring alert derived from real artifacts, data quality, or drift metrics."""

    severity: str
    code: str
    title: str
    message: str


class RunMonitoringRequest(BaseModel):
    """Request to compute and persist a monitoring snapshot."""

    model_config = ConfigDict(extra="forbid")
    window_days: int = Field(default=30, ge=1, le=365)


class MonitoringReportItem(BaseModel):
    """Persisted historical MonitoringReport snapshot."""

    id: UUID
    model_version_id: UUID
    window_start: datetime
    window_end: datetime
    sample_size: int
    status: str
    metrics: dict[str, Any]
    created_at: datetime


class MonitoringOverviewResponse(BaseModel):
    """Complete model monitoring dashboard payload."""

    model_info: ModelArtifactStatus
    performance: MonitoringPerformanceSummary
    predictions: PredictionMonitoringSummary
    data_quality: DataQualityMonitoringSummary
    drift: DriftMonitoringSummary
    alerts: list[MonitoringAlertItem]
    reports: list[MonitoringReportItem] = []
