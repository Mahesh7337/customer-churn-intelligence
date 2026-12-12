from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from backend.app.db.models import (
    Cluster,
    Customer,
    CustomerSegment,
    Explanation,
    Prediction,
    Recommendation,
    RetentionRule,
    SegmentationRun,
)


def list_retention_rules(db: Session) -> list[RetentionRule]:
    """Return all configured retention rules ordered by priority and code."""
    return list(
        db.scalars(
            select(RetentionRule).order_by(asc(RetentionRule.priority), asc(RetentionRule.code))
        ).all()
    )


def get_active_customer_segments_map(
    db: Session, customer_ids: list[str]
) -> dict[str, tuple[int, str]]:
    """Return {customer_id: (cluster_no, cluster_name)} for the active segmentation run."""
    run = db.scalar(select(SegmentationRun).where(SegmentationRun.is_active.is_(True)))
    if run is None or not customer_ids:
        return {}

    mapping: dict[str, tuple[int, str]] = {}
    for start in range(0, len(customer_ids), 500):
        chunk = customer_ids[start : start + 500]
        rows = db.execute(
            select(CustomerSegment.customer_id, Cluster.cluster_no, Cluster.name)
            .join(Cluster, CustomerSegment.cluster_id == Cluster.id)
            .where(CustomerSegment.run_id == run.id, CustomerSegment.customer_id.in_(chunk))
        ).all()
        for cid, c_no, c_name in rows:
            mapping[str(cid)] = (int(c_no), str(c_name))
    return mapping


def get_cached_explanations_map(
    db: Session, prediction_ids: list[uuid.UUID]
) -> dict[uuid.UUID, list[dict[str, Any]]]:
    """Return {prediction_id: contributions} for cached SHAP explanations."""
    if not prediction_ids:
        return {}
    mapping: dict[uuid.UUID, list[dict[str, Any]]] = {}
    for start in range(0, len(prediction_ids), 500):
        chunk = prediction_ids[start : start + 500]
        rows = db.scalars(
            select(Explanation).where(Explanation.prediction_id.in_(chunk))
        ).all()
        for row in rows:
            mapping[row.prediction_id] = list(row.contributions or [])
    return mapping


def get_recommendation_by_id(
    db: Session, recommendation_id: uuid.UUID
) -> Recommendation | None:
    """Return a single Recommendation record by ID."""
    return db.get(Recommendation, recommendation_id)


def get_recommendations_for_prediction(
    db: Session, prediction_id: uuid.UUID
) -> list[tuple[Recommendation, RetentionRule]]:
    """Return stored recommendations joined with their rule definitions for a prediction."""
    rows = db.execute(
        select(Recommendation, RetentionRule)
        .join(RetentionRule, Recommendation.rule_id == RetentionRule.id)
        .where(Recommendation.prediction_id == prediction_id)
        .order_by(asc(RetentionRule.priority), asc(RetentionRule.code))
    ).all()
    return [(rec, rule) for rec, rule in rows]


def save_generated_recommendations(
    db: Session,
    *,
    items: list[dict[str, Any]],
    prediction_ids_to_refresh: list[uuid.UUID],
) -> tuple[int, int]:
    """Persist rule recommendations idempotently while preserving non-'new' workflow actions."""
    preserved_pairs: set[tuple[uuid.UUID, uuid.UUID]] = set()
    deleted_count = 0

    for start in range(0, len(prediction_ids_to_refresh), 500):
        chunk_ids = prediction_ids_to_refresh[start : start + 500]
        existing_rows = list(
            db.scalars(
                select(Recommendation).where(Recommendation.prediction_id.in_(chunk_ids))
            ).all()
        )
        for rec in existing_rows:
            if rec.status == "new":
                db.delete(rec)
                deleted_count += 1
            else:
                preserved_pairs.add((rec.prediction_id, rec.rule_id))

    db.flush()

    created_count = 0
    for item in items:
        pair = (item["prediction_id"], item["rule_id"])
        if pair in preserved_pairs:
            continue
        db.add(
            Recommendation(
                prediction_id=item["prediction_id"],
                rule_id=item["rule_id"],
                action_snapshot=item["action_snapshot"],
                reason=item["reason"],
                status="new",
            )
        )
        created_count += 1

    db.commit()
    return created_count, deleted_count


def list_all_recommendations_with_context(
    db: Session,
) -> list[tuple[Recommendation, RetentionRule, Prediction, Customer | None]]:
    """Load persisted recommendations joined with rule, prediction, and optional customer."""
    stmt = (
        select(Recommendation, RetentionRule, Prediction, Customer)
        .join(RetentionRule, Recommendation.rule_id == RetentionRule.id)
        .join(Prediction, Recommendation.prediction_id == Prediction.id)
        .outerjoin(Customer, Prediction.customer_id == Customer.customer_id)
        .order_by(desc(Prediction.created_at), asc(RetentionRule.priority))
    )
    return list(db.execute(stmt).all())


def list_scored_customers_for_retention(
    db: Session,
    *,
    include_historical_churned: bool = False,
) -> list[Customer]:
    """Load dataset customers eligible for retention scoring/recommendation."""
    stmt = select(Customer).order_by(asc(Customer.customer_id))
    if not include_historical_churned:
        stmt = stmt.where((Customer.churn.is_(False)) | (Customer.churn.is_(None)))
    return list(db.scalars(stmt).all())
