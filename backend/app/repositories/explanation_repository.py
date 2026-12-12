from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.db.models import Explanation, Prediction


def get_explanation_by_prediction_id(
    db: Session, prediction_id: uuid.UUID
) -> Explanation | None:
    """Fetch a cached SHAP explanation by prediction_id."""
    return db.get(Explanation, prediction_id)


def save_explanation(
    db: Session,
    *,
    prediction_id: uuid.UUID,
    base_value: float,
    output_space: str,
    contributions: list[dict[str, Any]],
) -> Explanation:
    """Persist a local SHAP explanation in the explanations cache table."""
    existing = db.get(Explanation, prediction_id)
    if existing is not None:
        return existing

    record = Explanation(
        prediction_id=prediction_id,
        base_value=base_value,
        output_space=output_space,
        contributions=contributions,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_prediction_by_id(db: Session, prediction_id: uuid.UUID) -> Prediction | None:
    """Fetch a prediction record by UUID."""
    return db.get(Prediction, prediction_id)


def get_latest_prediction_for_customer_model(
    db: Session,
    customer_id: str,
    model_version_id: uuid.UUID,
) -> Prediction | None:
    """Fetch the most recent prediction for a customer under a given model version."""
    return db.scalar(
        select(Prediction)
        .where(
            Prediction.customer_id == customer_id,
            Prediction.model_version_id == model_version_id,
        )
        .order_by(desc(Prediction.created_at))
    )
