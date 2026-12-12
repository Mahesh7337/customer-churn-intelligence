from __future__ import annotations

import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, CreatedAtMixin

JSONType = JSONB().with_variant(JSON(), "sqlite")


class Customer(CreatedAtMixin, Base):
    """Ingested customer snapshot records."""

    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint("tenure >= 0", name="ck_customers_tenure_non_negative"),
        CheckConstraint("monthly_charges >= 0", name="ck_customers_monthly_charges_non_negative"),
        CheckConstraint(
            "total_charges IS NULL OR total_charges >= 0",
            name="ck_customers_total_charges_non_negative",
        ),
        Index("ix_customers_contract", "contract"),
    )

    customer_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    gender: Mapped[str] = mapped_column(String(16), nullable=False)
    senior_citizen: Mapped[bool] = mapped_column(Boolean, nullable=False)
    partner: Mapped[str] = mapped_column(String(8), nullable=False)
    dependents: Mapped[str] = mapped_column(String(8), nullable=False)
    tenure: Mapped[int] = mapped_column(Integer, nullable=False)
    phone_service: Mapped[str] = mapped_column(String(8), nullable=False)
    multiple_lines: Mapped[str] = mapped_column(String(32), nullable=False)
    internet_service: Mapped[str] = mapped_column(String(32), nullable=False)
    online_security: Mapped[str] = mapped_column(String(32), nullable=False)
    online_backup: Mapped[str] = mapped_column(String(32), nullable=False)
    device_protection: Mapped[str] = mapped_column(String(32), nullable=False)
    tech_support: Mapped[str] = mapped_column(String(32), nullable=False)
    streaming_tv: Mapped[str] = mapped_column(String(32), nullable=False)
    streaming_movies: Mapped[str] = mapped_column(String(32), nullable=False)
    contract: Mapped[str] = mapped_column(String(32), nullable=False)
    paperless_billing: Mapped[str] = mapped_column(String(8), nullable=False)
    payment_method: Mapped[str] = mapped_column(String(64), nullable=False)
    monthly_charges: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    total_charges: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    churn: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    predictions: Mapped[list["Prediction"]] = relationship(back_populates="customer")


class ModelVersion(CreatedAtMixin, Base):
    """Registered ML model versions and artifact metadata."""

    __tablename__ = "model_versions"
    __table_args__ = (
        Index(
            "uq_model_versions_single_active",
            "is_active",
            unique=True,
            postgresql_where=text("is_active IS TRUE"),
            sqlite_where=text("is_active = 1"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    params: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    threshold: Mapped[Decimal] = mapped_column(Numeric(5, 4), nullable=False)
    output_space: Mapped[str] = mapped_column(String(32), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    predictions: Mapped[list["Prediction"]] = relationship(back_populates="model_version")


class PredictionBatch(CreatedAtMixin, Base):
    """Batch CSV scoring job summary and row-level rejection log."""

    __tablename__ = "prediction_batches"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    scored_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    rejected_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    errors: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False, default=list)


class Prediction(CreatedAtMixin, Base):
    """Immutable audit log of every customer churn prediction."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint(
            "probability >= 0 AND probability <= 1",
            name="ck_predictions_probability_range",
        ),
        Index("ix_predictions_customer_created", "customer_id", "created_at"),
        Index("ix_predictions_created_at", "created_at"),
        Index("ix_predictions_risk_band", "risk_band"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[str | None] = mapped_column(
        String(20), ForeignKey("customers.customer_id"), nullable=True
    )
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id"), nullable=False
    )
    batch_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("prediction_batches.id"), nullable=True
    )
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    input: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    probability: Mapped[Decimal] = mapped_column(Numeric(6, 5), nullable=False)
    threshold: Mapped[Decimal] = mapped_column(Numeric(5, 4), nullable=False)
    predicted_churn: Mapped[bool] = mapped_column(Boolean, nullable=False)
    risk_band: Mapped[str] = mapped_column(String(16), nullable=False)

    customer: Mapped[Customer | None] = relationship(back_populates="predictions")
    model_version: Mapped[ModelVersion] = relationship(back_populates="predictions")
    explanation: Mapped["Explanation | None"] = relationship(
        back_populates="prediction", uselist=False
    )


class Explanation(CreatedAtMixin, Base):
    """Cached local SHAP attribution values for a prediction."""

    __tablename__ = "explanations"

    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("predictions.id"), primary_key=True
    )
    base_value: Mapped[float] = mapped_column(Float, nullable=False)
    output_space: Mapped[str] = mapped_column(String(32), nullable=False)
    contributions: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)

    prediction: Mapped[Prediction] = relationship(back_populates="explanation")


class SegmentationRun(CreatedAtMixin, Base):
    """K-Means segmentation runs and quality metrics."""

    __tablename__ = "segmentation_runs"
    __table_args__ = (
        Index(
            "uq_segmentation_runs_single_active",
            "is_active",
            unique=True,
            postgresql_where=text("is_active IS TRUE"),
            sqlite_where=text("is_active = 1"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    k: Mapped[int] = mapped_column(Integer, nullable=False)
    features: Mapped[list[str]] = mapped_column(JSONType, nullable=False)
    silhouette: Mapped[float] = mapped_column(Float, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class Cluster(CreatedAtMixin, Base):
    """Cluster metadata and user-editable names per segmentation run."""

    __tablename__ = "clusters"
    __table_args__ = (UniqueConstraint("run_id", "cluster_no", name="uq_clusters_run_no"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("segmentation_runs.id"), nullable=False
    )
    cluster_no: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(60), nullable=False)
    profile: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)


class CustomerSegment(CreatedAtMixin, Base):
    """Customer cluster assignment per segmentation run."""

    __tablename__ = "customer_segments"

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("segmentation_runs.id"), primary_key=True
    )
    customer_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("customers.customer_id"), primary_key=True
    )
    cluster_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("clusters.id"), nullable=False
    )


class RetentionRule(CreatedAtMixin, Base):
    """Declarative retention rules seeded from config/rules.yaml."""

    __tablename__ = "retention_rules"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code: Mapped[str] = mapped_column(String(16), nullable=False, unique=True)
    conditions: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)
    action: Mapped[str] = mapped_column(String(255), nullable=False)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False)
    estimated_cost: Mapped[Decimal | None] = mapped_column(Numeric(10, 2), nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class Recommendation(CreatedAtMixin, Base):
    """Tracked retention action suggestions linked to a prediction and rule."""

    __tablename__ = "recommendations"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("predictions.id"), nullable=False
    )
    rule_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("retention_rules.id"), nullable=False
    )
    action_snapshot: Mapped[str] = mapped_column(String(255), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="new")
    owner: Mapped[str | None] = mapped_column(String(100), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class MonitoringReport(CreatedAtMixin, Base):
    """Stored PSI and input quality drift reports."""

    __tablename__ = "monitoring_reports"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id"), nullable=False
    )
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(32), nullable=False)


class AppSetting(CreatedAtMixin, Base):
    """Key-value application configuration and dataset metadata."""

    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
    )
