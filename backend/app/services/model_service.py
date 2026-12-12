from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.app.db.models import ModelVersion
from backend.app.repositories import model_repository
from ml.evaluate import evaluate_at_threshold


def _model_to_summary(model: ModelVersion) -> dict[str, Any]:
    metrics = dict(model.metrics or {})
    return {
        "id": model.id,
        "name": model.name,
        "algorithm": model.algorithm,
        "version": model.version,
        "threshold": float(model.threshold),
        "output_space": model.output_space,
        "is_active": bool(model.is_active),
        "params": dict(model.params or {}),
        "cv_metrics": dict(metrics.get("cv_metrics", {})),
        "test_metrics": dict(metrics.get("test_metrics", {})),
        "training_seconds": metrics.get("training_seconds"),
        "is_selected": bool(metrics.get("is_selected", False)),
        "selection_reason": metrics.get("selection_reason"),
        "created_at": model.created_at,
    }


def list_models_payload(db: Session) -> dict[str, Any]:
    """Return all registered model versions and active version metadata."""
    models = model_repository.list_models(db)
    active = next((m for m in models if m.is_active), None)
    return {
        "models": [_model_to_summary(m) for m in models],
        "active_model_id": active.id if active else None,
        "active_version": active.version if active else None,
    }


def get_model_evaluation_payload(
    db: Session,
    model_id: UUID,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    """Return full evaluation report for one model, optionally previewing a custom threshold."""
    model = model_repository.get_model_by_id(db, model_id)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version '{model_id}' not found.",
        )

    metrics = dict(model.metrics or {})
    default_threshold = float(model.threshold)
    evaluated_threshold = (
        float(threshold_override) if threshold_override is not None else default_threshold
    )
    test_metrics = dict(metrics.get("test_metrics", {}))

    if threshold_override is not None:
        test_parquet = Path(model.artifact_path).parent / "test_predictions.parquet"
        if test_parquet.is_file():
            test_df = pd.read_parquet(test_parquet)
            recomputed = evaluate_at_threshold(
                test_df["y_true"], test_df["probability"], threshold=evaluated_threshold
            )
            test_metrics = {**test_metrics, **recomputed}

    return {
        "id": model.id,
        "name": model.name,
        "algorithm": model.algorithm,
        "version": model.version,
        "is_active": bool(model.is_active),
        "is_selected": bool(metrics.get("is_selected", False)),
        "selection_reason": metrics.get("selection_reason"),
        "default_threshold": default_threshold,
        "evaluated_threshold": evaluated_threshold,
        "train_rows": int(metrics.get("train_rows", 0)),
        "test_rows": int(metrics.get("test_rows", 0)),
        "cv_folds": int(metrics.get("cv_folds", 5)),
        "training_seconds": metrics.get("training_seconds"),
        "cv_metrics": dict(metrics.get("cv_metrics", {})),
        "oof_metrics": dict(metrics.get("oof_metrics", {})),
        "test_metrics": test_metrics,
        "group_metrics": dict(metrics.get("group_metrics", {})),
        "majority_baseline": dict(metrics.get("majority_baseline", {})),
        "comparison_table": list(metrics.get("comparison_table", [])),
    }


def activate_model_payload(db: Session, model_id: UUID) -> dict[str, Any]:
    """Activate the requested model version and return its updated summary."""
    updated = model_repository.activate_model(db, model_id)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version '{model_id}' not found.",
        )
    return _model_to_summary(updated)
