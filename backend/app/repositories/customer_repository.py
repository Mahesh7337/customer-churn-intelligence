from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from backend.app.db.models import AppSetting, Customer, RetentionRule

TENURE_BAND_ORDER = ["0-12m", "13-24m", "25-48m", "49+m"]


def _apply_customer_filters(
    stmt: Any,
    contract: str | None = None,
    tenure_band: str | None = None,
    internet_service: str | None = None,
) -> Any:
    """Apply optional dashboard/dataset filters to a Customer SQLAlchemy query."""
    if contract:
        stmt = stmt.where(Customer.contract == contract)
    if internet_service:
        stmt = stmt.where(Customer.internet_service == internet_service)
    if tenure_band == "0-12m":
        stmt = stmt.where(Customer.tenure <= 12)
    elif tenure_band == "13-24m":
        stmt = stmt.where(Customer.tenure >= 13, Customer.tenure <= 24)
    elif tenure_band == "25-48m":
        stmt = stmt.where(Customer.tenure >= 25, Customer.tenure <= 48)
    elif tenure_band == "49+m":
        stmt = stmt.where(Customer.tenure >= 49)
    return stmt


def _tenure_band_label(tenure: int) -> str:
    if tenure <= 12:
        return "0-12m"
    if tenure <= 24:
        return "13-24m"
    if tenure <= 48:
        return "25-48m"
    return "49+m"


def upsert_customers(db: Session, records: list[dict[str, Any]]) -> tuple[int, int]:
    """Insert new customers or update existing ones idempotently by customer_id."""
    if not records:
        return 0, 0

    inserted = 0
    updated = 0
    chunk_size = 500
    updatable_fields = [
        "gender",
        "senior_citizen",
        "partner",
        "dependents",
        "tenure",
        "phone_service",
        "multiple_lines",
        "internet_service",
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
        "contract",
        "paperless_billing",
        "payment_method",
        "monthly_charges",
        "total_charges",
        "churn",
    ]

    for start in range(0, len(records), chunk_size):
        chunk = records[start : start + chunk_size]
        ids = [row["customer_id"] for row in chunk]
        existing_rows = db.scalars(
            select(Customer).where(Customer.customer_id.in_(ids))
        ).all()
        existing_map = {row.customer_id: row for row in existing_rows}

        for row in chunk:
            payload = dict(row)
            payload["monthly_charges"] = Decimal(str(payload["monthly_charges"]))
            if payload["total_charges"] is not None:
                payload["total_charges"] = Decimal(str(payload["total_charges"]))

            existing = existing_map.get(payload["customer_id"])
            if existing is None:
                db.add(Customer(**payload))
                inserted += 1
            else:
                for field_name in updatable_fields:
                    setattr(existing, field_name, payload[field_name])
                updated += 1

    db.commit()
    return inserted, updated


def upsert_app_setting(db: Session, key: str, value: dict[str, Any]) -> None:
    """Create or update a setting entry in app_settings."""
    existing = db.get(AppSetting, key)
    now = datetime.now(timezone.utc)
    if existing is None:
        db.add(AppSetting(key=key, value=value, updated_at=now))
    else:
        existing.value = value
        existing.updated_at = now
    db.commit()


def get_app_setting(db: Session, key: str) -> dict[str, Any] | None:
    """Retrieve a setting JSON payload by key."""
    row = db.get(AppSetting, key)
    return row.value if row is not None else None


def seed_retention_rules(db: Session, rules: list[dict[str, Any]]) -> int:
    """Idempotently seed retention_rules from YAML configuration."""
    seeded = 0
    for rule in rules:
        code = str(rule["code"])
        existing = db.scalar(select(RetentionRule).where(RetentionRule.code == code))
        cost = (
            Decimal(str(rule["estimated_cost"]))
            if rule.get("estimated_cost") is not None
            else None
        )
        if existing is None:
            db.add(
                RetentionRule(
                    code=code,
                    conditions=list(rule.get("conditions", [])),
                    action=str(rule["action"]),
                    channel=str(rule["channel"]),
                    priority=int(rule["priority"]),
                    estimated_cost=cost,
                    enabled=bool(rule.get("enabled", True)),
                )
            )
            seeded += 1
    db.commit()
    return seeded


def get_dataset_statistics(
    db: Session,
    contract: str | None = None,
    tenure_band: str | None = None,
    internet_service: str | None = None,
) -> dict[str, Any]:
    """Compute real customer statistics and breakdowns directly from the database."""
    base_stmt = _apply_customer_filters(
        select(
            Customer.contract,
            Customer.internet_service,
            Customer.tenure,
            Customer.monthly_charges,
            Customer.total_charges,
            Customer.churn,
        ),
        contract=contract,
        tenure_band=tenure_band,
        internet_service=internet_service,
    )
    rows = db.execute(base_stmt).all()
    total_customers = len(rows)

    if total_customers == 0:
        return {
            "total_customers": 0,
            "churned_customers": 0,
            "non_churned_customers": 0,
            "unlabeled_customers": 0,
            "churn_percentage": None,
            "avg_monthly_charges": None,
            "avg_total_charges": None,
            "avg_tenure": None,
            "churn_by_contract": [],
            "churn_by_tenure_band": [],
            "churn_by_internet_service": [],
        }

    churned_customers = sum(1 for r in rows if r.churn is True)
    non_churned_customers = sum(1 for r in rows if r.churn is False)
    unlabeled_customers = total_customers - churned_customers - non_churned_customers
    labeled_count = churned_customers + non_churned_customers
    churn_percentage = (
        round((churned_customers / labeled_count) * 100.0, 2) if labeled_count > 0 else None
    )

    monthly_vals = [float(r.monthly_charges) for r in rows]
    total_vals = [float(r.total_charges) for r in rows if r.total_charges is not None]
    tenure_vals = [int(r.tenure) for r in rows]

    def _aggregate_group(group_fn: Any, ordered_keys: list[str] | None = None) -> list[dict[str, Any]]:
        buckets: dict[str, dict[str, int]] = {}
        for r in rows:
            label = group_fn(r)
            bucket = buckets.setdefault(label, {"total": 0, "churned": 0, "labeled": 0})
            bucket["total"] += 1
            if r.churn is True:
                bucket["churned"] += 1
                bucket["labeled"] += 1
            elif r.churn is False:
                bucket["labeled"] += 1

        keys = (
            [k for k in ordered_keys if k in buckets]
            if ordered_keys
            else sorted(buckets.keys())
        )
        result: list[dict[str, Any]] = []
        for key in keys:
            b = buckets[key]
            rate = round((b["churned"] / b["labeled"]) * 100.0, 2) if b["labeled"] > 0 else None
            result.append(
                {
                    "group": key,
                    "total": b["total"],
                    "churned": b["churned"],
                    "churn_rate": rate,
                }
            )
        return result

    return {
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "non_churned_customers": non_churned_customers,
        "unlabeled_customers": unlabeled_customers,
        "churn_percentage": churn_percentage,
        "avg_monthly_charges": round(sum(monthly_vals) / len(monthly_vals), 2),
        "avg_total_charges": (
            round(sum(total_vals) / len(total_vals), 2) if total_vals else None
        ),
        "avg_tenure": round(sum(tenure_vals) / len(tenure_vals), 2),
        "churn_by_contract": _aggregate_group(lambda r: r.contract),
        "churn_by_tenure_band": _aggregate_group(
            lambda r: _tenure_band_label(int(r.tenure)),
            ordered_keys=TENURE_BAND_ORDER,
        ),
        "churn_by_internet_service": _aggregate_group(lambda r: r.internet_service),
    }


def list_customers(
    db: Session,
    search: str | None = None,
    contract: str | None = None,
    internet_service: str | None = None,
    tenure_min: int | None = None,
    tenure_max: int | None = None,
    churn: bool | None = None,
    page: int = 1,
    page_size: int = 50,
    sort: str = "customer_id",
) -> tuple[list[Customer], int]:
    """Query customers with server-side filtering, sorting, and pagination."""
    stmt = select(Customer)
    if search:
        stmt = stmt.where(Customer.customer_id.ilike(f"%{search.strip()}%"))
    if contract:
        stmt = stmt.where(Customer.contract == contract)
    if internet_service:
        stmt = stmt.where(Customer.internet_service == internet_service)
    if tenure_min is not None:
        stmt = stmt.where(Customer.tenure >= tenure_min)
    if tenure_max is not None:
        stmt = stmt.where(Customer.tenure <= tenure_max)
    if churn is not None:
        stmt = stmt.where(Customer.churn.is_(churn))

    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0

    descending = sort.startswith("-")
    sort_key = sort.lstrip("-")
    sort_columns = {
        "customer_id": Customer.customer_id,
        "tenure": Customer.tenure,
        "monthly_charges": Customer.monthly_charges,
        "total_charges": Customer.total_charges,
        "contract": Customer.contract,
    }
    order_col = sort_columns.get(sort_key, Customer.customer_id)
    stmt = stmt.order_by(desc(order_col) if descending else asc(order_col))
    stmt = stmt.offset((page - 1) * page_size).limit(page_size)

    items = list(db.scalars(stmt).all())
    return items, int(total)


def get_customer_by_id(db: Session, customer_id: str) -> Customer | None:
    """Fetch a single customer record by customer_id."""
    return db.get(Customer, customer_id)


def fetch_all_customers_df(db: Session) -> pd.DataFrame:
    """Load all persisted customers into a pandas DataFrame for EDA and ML pipelines."""
    rows = db.scalars(select(Customer).order_by(Customer.customer_id)).all()
    if not rows:
        return pd.DataFrame()

    records = [
        {
            "customer_id": row.customer_id,
            "gender": row.gender,
            "senior_citizen": bool(row.senior_citizen),
            "partner": row.partner,
            "dependents": row.dependents,
            "tenure": int(row.tenure),
            "phone_service": row.phone_service,
            "multiple_lines": row.multiple_lines,
            "internet_service": row.internet_service,
            "online_security": row.online_security,
            "online_backup": row.online_backup,
            "device_protection": row.device_protection,
            "tech_support": row.tech_support,
            "streaming_tv": row.streaming_tv,
            "streaming_movies": row.streaming_movies,
            "contract": row.contract,
            "paperless_billing": row.paperless_billing,
            "payment_method": row.payment_method,
            "monthly_charges": float(row.monthly_charges),
            "total_charges": float(row.total_charges) if row.total_charges is not None else None,
            "churn": row.churn,
        }
        for row in rows
    ]
    return pd.DataFrame(records)
