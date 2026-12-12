from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.db.models import Customer
from backend.app.repositories import customer_repository, model_repository, prediction_repository
from ml.data import load_and_validate_csv, load_features_config
from ml.eda import compute_eda_report

logger = logging.getLogger("churn_platform.datasets")
_EDA_REPORT_CACHE: dict[tuple[str | None, int], dict[str, Any]] = {}


def _load_app_display_config(config_dir: Path) -> dict[str, Any]:
    config_file = config_dir / "config.yaml"
    if not config_file.is_file():
        return {}
    with config_file.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _load_rules_config(config_dir: Path) -> list[dict[str, Any]]:
    rules_file = config_dir / "rules.yaml"
    if not rules_file.is_file():
        return []
    with rules_file.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    return list(payload.get("rules", []))


def ingest_csv_to_database(
    db: Session,
    csv_path: Path,
    config_dir: Path = Path("config"),
) -> dict[str, Any]:
    """Validate CSV, idempotently upsert customers, seed defaults, and return ingestion summary."""
    features_cfg = load_features_config(config_dir / "features.yaml")
    result = load_and_validate_csv(csv_path, features_config=features_cfg, require_target=True)

    inserted, updated = customer_repository.upsert_customers(db, result.records)

    rules = _load_rules_config(config_dir)
    if rules:
        customer_repository.seed_retention_rules(db, rules)

    app_cfg = _load_app_display_config(config_dir)
    if app_cfg:
        customer_repository.upsert_app_setting(db, "platform_defaults", app_cfg)

    ingested_at = datetime.now(timezone.utc).isoformat()
    customer_repository.upsert_app_setting(
        db,
        "dataset_metadata",
        {
            "filename": csv_path.name,
            "sha256": result.sha256,
            "total_rows": result.total_rows,
            "valid_rows": result.valid_rows,
            "rejected_rows": result.rejected_rows,
            "ingested_at": ingested_at,
        },
    )
    _EDA_REPORT_CACHE.clear()

    return {
        "filename": csv_path.name,
        "sha256": result.sha256,
        "total_rows": result.total_rows,
        "valid_rows": result.valid_rows,
        "inserted_rows": inserted,
        "updated_rows": updated,
        "rejected_rows": result.rejected_rows,
        "errors": [err.to_dict() for err in result.errors],
        "statistics": result.statistics,
    }


def get_dataset_stats_payload(
    db: Session,
    contract: str | None = None,
    tenure_band: str | None = None,
    internet_service: str | None = None,
) -> dict[str, Any]:
    """Build real dataset statistics response from the database."""
    stats = customer_repository.get_dataset_statistics(
        db,
        contract=contract,
        tenure_band=tenure_band,
        internet_service=internet_service,
    )
    metadata = customer_repository.get_app_setting(db, "dataset_metadata") or {}
    return {
        **stats,
        "dataset_sha256": metadata.get("sha256"),
        "last_ingested_at": metadata.get("ingested_at"),
        "generated_at": datetime.now(timezone.utc),
    }


def get_dashboard_summary_payload(
    db: Session,
    settings: Settings,
    contract: str | None = None,
    tenure_band: str | None = None,
    internet_service: str | None = None,
) -> dict[str, Any]:
    """Build Executive Overview payload with live dataset stats and honest None for unscored ML metrics."""
    stats = customer_repository.get_dataset_statistics(
        db,
        contract=contract,
        tenure_band=tenure_band,
        internet_service=internet_service,
    )
    metadata = customer_repository.get_app_setting(db, "dataset_metadata") or {}
    app_cfg = _load_app_display_config(settings.config_dir)
    currency_symbol = str(app_cfg.get("display", {}).get("currency_symbol", "$"))

    risk_summary = prediction_repository.get_active_customer_risk_summary(
        db,
        contract=contract,
        tenure_band=tenure_band,
        internet_service=internet_service,
    )
    active_model = model_repository.get_active_model(db)
    active_model_summary: dict[str, Any] | None = None
    top_drivers: list[dict[str, Any]] = []
    if active_model is not None:
        m_metrics = dict(active_model.metrics or {})
        test_m = dict(m_metrics.get("test_metrics", {}))
        active_model_summary = {
            "version": active_model.version,
            "name": active_model.name,
            "algorithm": active_model.algorithm,
            "threshold": float(active_model.threshold),
            "pr_auc": test_m.get("pr_auc"),
            "roc_auc": test_m.get("roc_auc"),
            "recall": test_m.get("recall"),
            "precision": test_m.get("precision"),
            "f1": test_m.get("f1"),
            "brier_score": test_m.get("brier_score"),
        }
        try:
            from backend.app.services import explain_service

            global_shap = explain_service.get_global_explanation(
                db, model_version=active_model.version
            )
            top_drivers = list(global_shap.get("importance", []))[:8]
        except Exception:
            top_drivers = []

    return {
        "total_customers": stats["total_customers"],
        "churned_customers": stats["churned_customers"],
        "non_churned_customers": stats["non_churned_customers"],
        "churn_percentage": stats["churn_percentage"],
        "avg_monthly_charges": stats["avg_monthly_charges"],
        "avg_tenure": stats["avg_tenure"],
        "high_risk_active_customers": risk_summary["high_risk_active_customers"],
        "monthly_revenue_at_risk": risk_summary["monthly_revenue_at_risk"],
        "currency_symbol": currency_symbol,
        "churn_by_contract": stats["churn_by_contract"],
        "churn_by_tenure_band": stats["churn_by_tenure_band"],
        "churn_by_internet_service": stats["churn_by_internet_service"],
        "risk_split": risk_summary["risk_split"],
        "priority_customers": risk_summary["priority_customers"],
        "top_drivers": top_drivers,
        "active_model_summary": active_model_summary,
        "dataset_sha256": metadata.get("sha256"),
        "last_ingested_at": metadata.get("ingested_at"),
        "generated_at": datetime.now(timezone.utc),
    }


def get_eda_report_payload(db: Session) -> dict[str, Any]:
    """Compute EDA, data-quality, correlation, and engineered feature report with SHA-256 caching."""
    metadata = customer_repository.get_app_setting(db, "dataset_metadata") or {}
    row_count = int(db.scalar(select(func.count()).select_from(Customer)) or 0)
    cache_key = (metadata.get("sha256"), row_count)
    cached = _EDA_REPORT_CACHE.get(cache_key)
    if cached is not None:
        return {**cached, "generated_at": datetime.now(timezone.utc)}

    t0 = time.perf_counter()
    df = customer_repository.fetch_all_customers_df(db)
    report = compute_eda_report(df)
    logger.info("Computed EDA report (%d rows) in %.1f ms", row_count, (time.perf_counter() - t0) * 1000)
    payload = {
        **report,
        "dataset_sha256": metadata.get("sha256"),
        "last_ingested_at": metadata.get("ingested_at"),
    }
    if row_count > 0:
        _EDA_REPORT_CACHE[cache_key] = payload
    return {**payload, "generated_at": datetime.now(timezone.utc)}
