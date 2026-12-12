import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import require_admin_key, require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.dataset import (
    DatasetStatsResponse,
    EDAReportResponse,
    IngestionSummaryResponse,
)
from backend.app.services import dataset_service
from ml.data import DatasetValidationError

router = APIRouter()

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


@router.get(
    "/datasets/stats",
    response_model=DatasetStatsResponse,
    dependencies=[Depends(require_api_key)],
)
def get_dataset_stats(
    contract: Optional[str] = Query(default=None),
    tenure_band: Optional[str] = Query(default=None),
    internet_service: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> DatasetStatsResponse:
    """Return actual dataset statistics computed from persisted customer records."""
    payload = dataset_service.get_dataset_stats_payload(
        db,
        contract=contract,
        tenure_band=tenure_band,
        internet_service=internet_service,
    )
    return DatasetStatsResponse(**payload)


@router.get(
    "/datasets/eda",
    response_model=EDAReportResponse,
    dependencies=[Depends(require_api_key)],
)
def get_dataset_eda(db: Session = Depends(get_db)) -> EDAReportResponse:
    """Return full EDA, data-quality, correlation, and feature-engineering report from DB."""
    payload = dataset_service.get_eda_report_payload(db)
    return EDAReportResponse(**payload)


@router.post(
    "/datasets/ingest",
    response_model=IngestionSummaryResponse,
    dependencies=[Depends(require_admin_key)],
)
async def ingest_dataset(
    file: Optional[UploadFile] = File(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IngestionSummaryResponse:
    """Validate and ingest either an uploaded CSV or the configured DATA_PATH CSV."""
    if file is None:
        try:
            summary = dataset_service.ingest_csv_to_database(
                db,
                csv_path=settings.data_path,
                config_dir=settings.config_dir,
            )
            return IngestionSummaryResponse(**summary)
        except DatasetValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc

    safe_name = Path(file.filename or "").name
    if not safe_name.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are accepted.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty.",
        )
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded file exceeds 5 MB limit.",
        )
    try:
        content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be UTF-8 encoded text CSV.",
        ) from exc

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        summary = dataset_service.ingest_csv_to_database(
            db,
            csv_path=tmp_path,
            config_dir=settings.config_dir,
        )
        summary["filename"] = Path(file.filename).name
        return IngestionSummaryResponse(**summary)
    except DatasetValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
