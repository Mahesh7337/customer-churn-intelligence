from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from backend.app.db.models import Customer, MonitoringReport, PredictionBatch


def get_database_data_quality_counts(db: Session) -> dict[str, Any]:
    """Compute actual customer missingness, duplicates, and batch rejection counts."""
    customers = list(db.scalars(select(Customer)).all())
    total_customers = len(customers)

    missing_by_col: dict[str, int] = {}
    seen_ids: set[str] = set()
    duplicate_ids = 0
    null_total_charges = 0

    for cust in customers:
        if cust.customer_id in seen_ids:
            duplicate_ids += 1
        seen_ids.add(cust.customer_id)
        if cust.total_charges is None:
            null_total_charges += 1

    if null_total_charges > 0:
        missing_by_col["total_charges"] = null_total_charges

    batch_totals = db.execute(
        select(
            func.coalesce(func.sum(PredictionBatch.total_rows), 0),
            func.coalesce(func.sum(PredictionBatch.rejected_rows), 0),
        )
    ).first()
    batch_total_rows = int(batch_totals[0]) if batch_totals else 0
    batch_rejected_rows = int(batch_totals[1]) if batch_totals else 0

    missing_total = sum(missing_by_col.values())
    if total_customers == 0:
        validation_status = "No Data"
    elif duplicate_ids > 0 or batch_rejected_rows > 0:
        validation_status = "Warnings"
    elif missing_total > 0:
        validation_status = "Passed with Imputation Notes"
    else:
        validation_status = "Healthy"

    return {
        "dataset_loaded": total_customers > 0,
        "total_customers": total_customers,
        "missing_values_total": missing_total,
        "missing_by_column": missing_by_col,
        "duplicate_customer_ids": duplicate_ids,
        "batch_total_rows": batch_total_rows,
        "batch_rejected_rows": batch_rejected_rows,
        "validation_status": validation_status,
    }


def create_monitoring_report(
    db: Session,
    *,
    model_version_id: uuid.UUID,
    window_start: datetime,
    window_end: datetime,
    sample_size: int,
    metrics: dict[str, Any],
    status: str,
) -> MonitoringReport:
    """Persist a MonitoringReport audit record."""
    report = MonitoringReport(
        model_version_id=model_version_id,
        window_start=window_start,
        window_end=window_end,
        sample_size=sample_size,
        metrics=metrics,
        status=status,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def list_monitoring_reports(db: Session, limit: int = 20) -> list[MonitoringReport]:
    """Return stored monitoring snapshots ordered newest first."""
    return list(
        db.scalars(
            select(MonitoringReport).order_by(desc(MonitoringReport.created_at)).limit(limit)
        ).all()
    )
