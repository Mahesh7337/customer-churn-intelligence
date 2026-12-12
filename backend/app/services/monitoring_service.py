from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.repositories import (
    customer_repository,
    model_repository,
    monitoring_repository,
    prediction_repository,
)
from ml.monitor import (
    evaluate_drift_against_baseline,
    load_baseline_stats,
    load_model_metadata,
    verify_model_artifact,
)


def _get_monitoring_config(db: Session, config_dir: Path) -> dict[str, Any]:
    defaults = customer_repository.get_app_setting(db, "platform_defaults")
    if not defaults or "monitoring" not in defaults:
        cfg_file = config_dir / "config.yaml"
        if cfg_file.is_file():
            with cfg_file.open("r", encoding="utf-8") as fh:
                defaults = yaml.safe_load(fh) or {}
        else:
            defaults = {}
    mon = defaults.get("monitoring", {})
    return {
        "window_days": int(mon.get("window_days", 30)),
        "min_sample_size": int(mon.get("min_sample_size", 100)),
        "psi_stable_max": float(mon.get("psi_stable_max", 0.10)),
        "psi_watch_max": float(mon.get("psi_watch_max", 0.25)),
    }


def _build_alerts(
    *,
    model_info: dict[str, Any],
    data_quality: dict[str, Any],
    predictions: dict[str, Any],
    drift: dict[str, Any],
) -> list[dict[str, str]]:
    """Build factual monitoring alerts strictly from real observed checks."""
    alerts: list[dict[str, str]] = []

    if not model_info["has_active_model"]:
        alerts.append(
            {
                "severity": "critical",
                "code": "NO_ACTIVE_MODEL",
                "title": "No Active Prediction Model",
                "message": "No active churn model is registered. Train and activate a model before scoring.",
            }
        )
    elif not model_info["checksum_valid"]:
        alerts.append(
            {
                "severity": "critical",
                "code": "ARTIFACT_INTEGRITY",
                "title": "Model Artifact Verification Failed",
                "message": model_info["status_message"],
            }
        )

    if not data_quality["dataset_loaded"]:
        alerts.append(
            {
                "severity": "warning",
                "code": "NO_DATASET",
                "title": "Customer Dataset Missing",
                "message": "No customer records are loaded in the database.",
            }
        )
    elif data_quality["duplicate_customer_ids"] > 0 or data_quality["batch_rejected_rows"] > 0:
        alerts.append(
            {
                "severity": "warning",
                "code": "DATA_QUALITY",
                "title": "Data Validation Warnings Detected",
                "message": (
                    f"{data_quality['duplicate_customer_ids']} duplicate IDs and "
                    f"{data_quality['batch_rejected_rows']} rejected batch rows recorded."
                ),
            }
        )

    trend = predictions.get("daily_trend") or []
    if len(trend) >= 2:
        prev_day = int(trend[-2]["total"])
        last_day = int(trend[-1]["total"])
        if prev_day > 0 and max(prev_day, last_day) >= 10:
            ratio = last_day / prev_day
            if ratio >= 2.0 or ratio <= 0.5:
                alerts.append(
                    {
                        "severity": "warning",
                        "code": "VOLUME_SHIFT",
                        "title": "Significant Prediction Volume Change",
                        "message": (
                            f"Daily prediction volume shifted from {prev_day:,} ({trend[-2]['date']}) "
                            f"to {last_day:,} ({trend[-1]['date']})."
                        ),
                    }
                )

    if not drift["available"]:
        alerts.append(
            {
                "severity": "info",
                "code": "DRIFT_UNAVAILABLE",
                "title": "Drift Monitoring Unavailable",
                "message": str(drift.get("reason") or "Insufficient reference or live prediction data."),
            }
        )
    elif drift["overall_status"] == "investigate":
        drifting_names = [
            f["feature"] for f in drift.get("feature_drift", []) if f["status"] == "investigate"
        ]
        alerts.append(
            {
                "severity": "critical",
                "code": "DRIFT_INVESTIGATE",
                "title": "Population Drift Exceeds Investigate Threshold",
                "message": (
                    f"Overall drift status is 'investigate' (features: {', '.join(drifting_names) or 'prediction score'})."
                ),
            }
        )
    elif drift["overall_status"] == "watch":
        alerts.append(
            {
                "severity": "warning",
                "code": "DRIFT_WATCH",
                "title": "Moderate Input or Score Drift",
                "message": f"{drift['features_drifting']} feature(s) entered the PSI watch band.",
            }
        )

    return alerts


def get_monitoring_overview_payload(
    db: Session,
    settings: Settings,
    *,
    window_days: int | None = None,
) -> dict[str, Any]:
    """Assemble real model info, saved CV/OOF/Test metrics, prediction telemetry, DQ, and drift."""
    mon_cfg = _get_monitoring_config(db, settings.config_dir)
    effective_window = window_days or mon_cfg["window_days"]
    now = datetime.now(timezone.utc)
    window_start = now - timedelta(days=effective_window)

    active = model_repository.get_active_model(db)
    if active is None:
        model_info = {
            "has_active_model": False,
            "status": "unavailable",
            "status_message": "No active churn model registered.",
        }
        performance = {"available": False, "cv_metrics": {}, "oof_metrics": {}, "test_metrics": {}}
        baseline_stats = None
    else:
        artifact_path = Path(active.artifact_path)
        verification = verify_model_artifact(artifact_path, active.artifact_sha256)
        file_meta = load_model_metadata(artifact_path)
        metrics_blob = dict(active.metrics or {})

        model_info = {
            "has_active_model": True,
            "name": active.name,
            "version": active.version,
            "algorithm": active.algorithm,
            "trained_at": active.created_at,
            "training_dataset_sha256": active.dataset_sha256,
            "train_rows": int(metrics_blob.get("train_rows", 0)),
            "test_rows": int(metrics_blob.get("test_rows", 0)),
            "cv_folds": int(metrics_blob.get("cv_folds", 0)),
            "threshold": float(active.threshold),
            "calibration_method": file_meta.get("calibration_method"),
            **verification,
            "status_message": verification["message"],
        }
        performance = {
            "available": bool(metrics_blob.get("test_metrics")),
            "cv_metrics": dict(metrics_blob.get("cv_metrics", {})),
            "oof_metrics": dict(metrics_blob.get("oof_metrics", {})),
            "test_metrics": dict(metrics_blob.get("test_metrics", {})),
        }
        baseline_stats = load_baseline_stats(artifact_path)

    telemetry = prediction_repository.get_prediction_monitoring_telemetry(
        db, window_start=window_start
    )
    data_quality = monitoring_repository.get_database_data_quality_counts(db)

    drift = evaluate_drift_against_baseline(
        live_inputs=telemetry["live_inputs"],
        live_probabilities=telemetry["live_probabilities"],
        baseline_stats=baseline_stats,
        min_sample_size=mon_cfg["min_sample_size"],
        psi_stable_max=mon_cfg["psi_stable_max"],
        psi_watch_max=mon_cfg["psi_watch_max"],
    )

    predictions_summary = {
        k: v for k, v in telemetry.items() if k not in {"live_inputs", "live_probabilities"}
    }

    alerts = _build_alerts(
        model_info=model_info,
        data_quality=data_quality,
        predictions=predictions_summary,
        drift=drift,
    )

    reports = [
        {
            "id": r.id,
            "model_version_id": r.model_version_id,
            "window_start": r.window_start,
            "window_end": r.window_end,
            "sample_size": r.sample_size,
            "status": r.status,
            "metrics": dict(r.metrics or {}),
            "created_at": r.created_at,
        }
        for r in monitoring_repository.list_monitoring_reports(db)
    ]

    return {
        "model_info": model_info,
        "performance": performance,
        "predictions": predictions_summary,
        "data_quality": data_quality,
        "drift": drift,
        "alerts": alerts,
        "reports": reports,
    }


def run_and_persist_monitoring_snapshot(
    db: Session,
    settings: Settings,
    *,
    window_days: int = 30,
) -> dict[str, Any]:
    """Compute monitoring check against active model baseline and persist a MonitoringReport."""
    active = model_repository.get_active_model(db)
    if active is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No active churn prediction model is registered.",
        )

    overview = get_monitoring_overview_payload(db, settings, window_days=window_days)
    now = datetime.now(timezone.utc)
    window_start = now - timedelta(days=window_days)
    drift = overview["drift"]

    report = monitoring_repository.create_monitoring_report(
        db,
        model_version_id=active.id,
        window_start=window_start,
        window_end=now,
        sample_size=int(drift["sample_size"]),
        metrics={
            "score_psi": drift["score_psi"],
            "score_status": drift["score_status"],
            "features_drifting": drift["features_drifting"],
            "feature_drift": drift["feature_drift"],
            "reason": drift.get("reason"),
            "min_sample_size": drift["min_sample_size"],
        },
        status=str(drift["overall_status"]),
    )
    return {
        "id": report.id,
        "model_version_id": report.model_version_id,
        "window_start": report.window_start,
        "window_end": report.window_end,
        "sample_size": report.sample_size,
        "status": report.status,
        "metrics": dict(report.metrics or {}),
        "created_at": report.created_at,
    }


def list_monitoring_reports_payload(db: Session) -> list[dict[str, Any]]:
    """Return historical MonitoringReport snapshots."""
    return [
        {
            "id": r.id,
            "model_version_id": r.model_version_id,
            "window_start": r.window_start,
            "window_end": r.window_end,
            "sample_size": r.sample_size,
            "status": r.status,
            "metrics": dict(r.metrics or {}),
            "created_at": r.created_at,
        }
        for r in monitoring_repository.list_monitoring_reports(db)
    ]
