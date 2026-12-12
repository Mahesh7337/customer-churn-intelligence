from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.dataset import DashboardSummaryResponse
from backend.app.services import dataset_service

router = APIRouter()


@router.get(
    "/dashboard/summary",
    response_model=DashboardSummaryResponse,
    dependencies=[Depends(require_api_key)],
)
def get_dashboard_summary(
    contract: Optional[str] = Query(default=None),
    tenure_band: Optional[str] = Query(default=None),
    internet_service: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DashboardSummaryResponse:
    """Return Executive Overview metrics derived from database records."""
    payload = dataset_service.get_dashboard_summary_payload(
        db=db,
        settings=settings,
        contract=contract,
        tenure_band=tenure_band,
        internet_service=internet_service,
    )
    return DashboardSummaryResponse(**payload)
