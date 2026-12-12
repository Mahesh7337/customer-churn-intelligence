from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class RunSegmentationRequest(BaseModel):
    """Request to run K-Means clustering (auto-select k if omitted, or fixed k in 2..8)."""

    model_config = ConfigDict(extra="forbid")
    k: int | None = Field(default=None, ge=2, le=8)


class RenameClusterRequest(BaseModel):
    """Request to rename an existing cluster."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., min_length=1, max_length=60)


class ClusterProfileItem(BaseModel):
    """Persisted cluster record and its statistical profile."""

    id: UUID
    cluster_no: int
    name: str
    customer_count: int
    customer_share_pct: float
    avg_tenure: float
    median_tenure: float
    avg_monthly_charges: float
    median_monthly_charges: float
    avg_total_charges: float
    avg_addon_count: float
    contract_distribution: dict[str, Any]
    internet_service_distribution: dict[str, Any]
    payment_method_distribution: dict[str, Any]
    observed_churn_pct: float | None = None
    avg_predicted_risk_pct: float | None = None
    description: str


class SegmentationOverviewResponse(BaseModel):
    """Complete segmentation state, evaluation curves, profiles, PCA scatter, and Value x Risk."""

    run_id: UUID | None = None
    k: int | None = None
    features: list[str] = []
    silhouette: float | None = None
    inertia: float | None = None
    pca_variance_ratio: list[float] = []
    k_evaluation: list[dict[str, Any]] = []
    selection_reason: str | None = None
    total_customers: int = 0
    filtered_customers: int = 0
    clusters: list[ClusterProfileItem] = []
    pca_points: list[dict[str, Any]] = []
    value_x_risk: list[dict[str, Any]] = []
    created_at: datetime | None = None


class ClusterListResponse(BaseModel):
    """List of cluster profiles and distribution for the active run."""

    run_id: UUID
    k: int
    silhouette: float
    clusters: list[ClusterProfileItem]


class CustomerSegmentLookupResponse(BaseModel):
    """Individual customer cluster assignment and cluster profile."""

    customer_id: str
    run_id: UUID
    cluster_id: UUID
    cluster_no: int
    cluster_name: str
    tenure: int
    contract: str
    internet_service: str
    payment_method: str
    monthly_charges: float
    total_charges: float | None = None
    churn: bool | None = None
    probability: float | None = None
    risk_band: str | None = None
    cluster_profile: ClusterProfileItem
