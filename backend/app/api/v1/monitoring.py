from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.monitoring import (
    MonitoringOverviewResponse,
    MonitoringReportItem,
    RunMonitoringRequest,
)
from backend.app.services import monitoring_service

router = APIRouter()


@router.get(
    "/monitoring",
    response_model=MonitoringOverviewResponse,
    dependencies=[Depends(require_api_key)],
)
def get_monitoring_overview(
    window_days: Optional[int] = Query(default=None, ge=1, le=365),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MonitoringOverviewResponse:
    """Return model metadata, evaluation metrics, prediction logs, data quality, drift, and alerts."""
    payload = monitoring_service.get_monitoring_overview_payload(
        db, settings, window_days=window_days
    )
    return MonitoringOverviewResponse(**payload)


@router.post(
    "/monitoring/run",
    response_model=MonitoringReportItem,
    dependencies=[Depends(require_api_key)],
)
def run_monitoring(
    payload: RunMonitoringRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MonitoringReportItem:
    """Evaluate drift against training baseline_stats.json and store a MonitoringReport."""
    req = payload or RunMonitoringRequest()
    result = monitoring_service.run_and_persist_monitoring_snapshot(
        db, settings, window_days=req.window_days
    )
    return MonitoringReportItem(**result)


@router.get(
    "/monitoring/reports",
    response_model=list[MonitoringReportItem],
    dependencies=[Depends(require_api_key)],
)
def list_monitoring_reports(db: Session = Depends(get_db)) -> list[MonitoringReportItem]:
    """List historical MonitoringReport records ordered newest first."""
    return [
        MonitoringReportItem(**item)
        for item in monitoring_service.list_monitoring_reports_payload(db)
    ]
