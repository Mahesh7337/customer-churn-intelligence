from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.segment import (
    ClusterListResponse,
    ClusterProfileItem,
    CustomerSegmentLookupResponse,
    RenameClusterRequest,
    RunSegmentationRequest,
    SegmentationOverviewResponse,
)
from backend.app.services import segmentation_service

router = APIRouter()


@router.post(
    "/segments/run",
    response_model=SegmentationOverviewResponse,
    dependencies=[Depends(require_api_key)],
)
def run_segmentation(
    payload: RunSegmentationRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SegmentationOverviewResponse:
    """Execute K-Means clustering across ingested customers and store assignments."""
    chosen_k = payload.k if payload is not None else None
    result = segmentation_service.run_and_persist_segmentation(db, settings, k=chosen_k)
    return SegmentationOverviewResponse(**result)


@router.get(
    "/segments",
    response_model=SegmentationOverviewResponse,
    dependencies=[Depends(require_api_key)],
)
def get_segmentation_overview(
    cluster_no: Optional[int] = Query(default=None, ge=0),
    contract: Optional[str] = Query(default=None),
    internet_service: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> SegmentationOverviewResponse:
    """Return active segmentation summary, elbow/silhouette evaluation, profiles, and PCA points."""
    result = segmentation_service.get_active_segmentation_payload(
        db,
        cluster_no=cluster_no,
        contract=contract,
        internet_service=internet_service,
    )
    return SegmentationOverviewResponse(**result)


@router.get(
    "/segments/clusters",
    response_model=ClusterListResponse,
    dependencies=[Depends(require_api_key)],
)
def list_cluster_profiles(db: Session = Depends(get_db)) -> ClusterListResponse:
    """Return cluster profiles and customer counts for the active segmentation run."""
    return ClusterListResponse(**segmentation_service.get_cluster_profiles_payload(db))


@router.get(
    "/segments/customer/{customer_id}",
    response_model=CustomerSegmentLookupResponse,
    dependencies=[Depends(require_api_key)],
)
def get_customer_segment(
    customer_id: str,
    db: Session = Depends(get_db),
) -> CustomerSegmentLookupResponse:
    """Look up a single customer's cluster assignment and cluster profile."""
    return CustomerSegmentLookupResponse(
        **segmentation_service.get_customer_cluster_payload(db, customer_id)
    )


@router.patch(
    "/segments/clusters/{cluster_id}",
    response_model=ClusterProfileItem,
    dependencies=[Depends(require_api_key)],
)
def rename_cluster(
    cluster_id: UUID,
    payload: RenameClusterRequest,
    db: Session = Depends(get_db),
) -> ClusterProfileItem:
    """Rename an existing cluster label."""
    return ClusterProfileItem(
        **segmentation_service.rename_cluster_payload(db, cluster_id, payload.name)
    )
