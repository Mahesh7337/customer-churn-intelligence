from __future__ import annotations

import uuid

from sqlalchemy import desc, select, update
from sqlalchemy.orm import Session

from backend.app.db.models import ModelVersion


def list_models(db: Session) -> list[ModelVersion]:
    """Return all registered model versions ordered newest first."""
    return list(db.scalars(select(ModelVersion).order_by(desc(ModelVersion.created_at))).all())


def get_active_model(db: Session) -> ModelVersion | None:
    """Return the currently active model version, or None if none is active."""
    return db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))


def get_model_by_id(db: Session, model_id: uuid.UUID) -> ModelVersion | None:
    """Fetch a registered model version by UUID."""
    return db.get(ModelVersion, model_id)


def activate_model(db: Session, model_id: uuid.UUID) -> ModelVersion | None:
    """Atomically deactivate any current active model and activate the requested version."""
    target = db.get(ModelVersion, model_id)
    if target is None:
        return None
    db.execute(update(ModelVersion).values(is_active=False))
    target.is_active = True
    db.commit()
    db.refresh(target)
    return target
