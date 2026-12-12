from datetime import datetime
from typing import Any

from pydantic import BaseModel


class GroupChurnStat(BaseModel):
    """Observed churn breakdown for a single category or band."""

    group: str
    total: int
    churned: int
    churn_rate: float | None


class DatasetStatsResponse(BaseModel):
    """Real dataset summary statistics computed from persisted customers."""

    total_customers: int
    churned_customers: int
    non_churned_customers: int
    unlabeled_customers: int
    churn_percentage: float | None
    avg_monthly_charges: float | None
    avg_total_charges: float | None
    avg_tenure: float | None
    churn_by_contract: list[GroupChurnStat]
    churn_by_tenure_band: list[GroupChurnStat]
    churn_by_internet_service: list[GroupChurnStat]
    risk_split: list[dict[str, Any]] = []
    priority_customers: list[dict[str, Any]] = []
    top_drivers: list[dict[str, Any]] = []
    active_model_summary: dict[str, Any] | None = None
    dataset_sha256: str | None
    last_ingested_at: str | None
    generated_at: datetime


class IngestionSummaryResponse(BaseModel):
    """Result returned by dataset ingestion operations."""

    filename: str
    sha256: str
    total_rows: int
    valid_rows: int
    inserted_rows: int
    updated_rows: int
    rejected_rows: int
    errors: list[dict[str, Any]]
    statistics: dict[str, Any]


class DashboardSummaryResponse(BaseModel):
    """Executive Overview summary combining dataset metrics and model-dependent placeholders."""

    total_customers: int
    churned_customers: int
    non_churned_customers: int
    churn_percentage: float | None
    avg_monthly_charges: float | None
    avg_tenure: float | None
    high_risk_active_customers: int | None
    monthly_revenue_at_risk: float | None
    currency_symbol: str
    churn_by_contract: list[GroupChurnStat]
    churn_by_tenure_band: list[GroupChurnStat]
    churn_by_internet_service: list[GroupChurnStat]
    risk_split: list[dict[str, Any]] = []
    priority_customers: list[dict[str, Any]] = []
    top_drivers: list[dict[str, Any]] = []
    active_model_summary: dict[str, Any] | None = None
    dataset_sha256: str | None
    last_ingested_at: str | None
    generated_at: datetime


class EDAReportResponse(BaseModel):
    """Comprehensive EDA, data quality, correlation, and feature engineering payload."""

    empty: bool
    summary: dict[str, Any] = {}
    data_quality: dict[str, Any] = {}
    churn_distribution: list[dict[str, Any]] = []
    demographics: dict[str, Any] = {}
    services: dict[str, Any] = {}
    contracts_and_payments: dict[str, Any] = {}
    financial_and_tenure: dict[str, Any] = {}
    correlations: dict[str, Any] = {}
    feature_engineering: dict[str, Any] = {}
    dataset_sha256: str | None = None
    last_ingested_at: str | None = None
    generated_at: datetime
