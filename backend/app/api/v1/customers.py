from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.repositories import customer_repository, prediction_repository
from backend.app.schemas.customer import CustomerDetail, CustomerListResponse, CustomerSummary

router = APIRouter()


@router.get(
    "/customers",
    response_model=CustomerListResponse,
    dependencies=[Depends(require_api_key)],
)
def list_customers(
    search: Optional[str] = Query(default=None),
    contract: Optional[str] = Query(default=None),
    internet_service: Optional[str] = Query(default=None),
    tenure_min: Optional[int] = Query(default=None, ge=0),
    tenure_max: Optional[int] = Query(default=None, ge=0),
    churn: Optional[bool] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    sort: str = Query(default="customer_id"),
    db: Session = Depends(get_db),
) -> CustomerListResponse:
    """Return paginated, server-filtered customer records."""
    items, total = customer_repository.list_customers(
        db=db,
        search=search,
        contract=contract,
        internet_service=internet_service,
        tenure_min=tenure_min,
        tenure_max=tenure_max,
        churn=churn,
        page=page,
        page_size=page_size,
        sort=sort,
    )
    latest_preds = prediction_repository.get_latest_predictions_by_customer_ids(
        db, [row.customer_id for row in items]
    )
    summaries = [
        CustomerSummary(
            customer_id=row.customer_id,
            gender=row.gender,
            senior_citizen=row.senior_citizen,
            tenure=row.tenure,
            contract=row.contract,
            internet_service=row.internet_service,
            payment_method=row.payment_method,
            monthly_charges=float(row.monthly_charges),
            total_charges=float(row.total_charges) if row.total_charges is not None else None,
            churn=row.churn,
            probability=(
                float(latest_preds[row.customer_id].probability)
                if row.customer_id in latest_preds
                else None
            ),
            risk_band=(
                latest_preds[row.customer_id].risk_band
                if row.customer_id in latest_preds
                else None
            ),
        )
        for row in items
    ]
    return CustomerListResponse(
        items=summaries,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/customers/{customer_id}",
    response_model=CustomerDetail,
    dependencies=[Depends(require_api_key)],
)
def get_customer(
    customer_id: str,
    db: Session = Depends(get_db),
) -> CustomerDetail:
    """Fetch a single customer's full profile by customer_id."""
    row = customer_repository.get_customer_by_id(db, customer_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer '{customer_id}' not found.",
        )
    latest_pred = prediction_repository.get_latest_predictions_by_customer_ids(db, [customer_id]).get(
        customer_id
    )
    return CustomerDetail(
        customer_id=row.customer_id,
        gender=row.gender,
        senior_citizen=row.senior_citizen,
        partner=row.partner,
        dependents=row.dependents,
        tenure=row.tenure,
        phone_service=row.phone_service,
        multiple_lines=row.multiple_lines,
        internet_service=row.internet_service,
        online_security=row.online_security,
        online_backup=row.online_backup,
        device_protection=row.device_protection,
        tech_support=row.tech_support,
        streaming_tv=row.streaming_tv,
        streaming_movies=row.streaming_movies,
        contract=row.contract,
        paperless_billing=row.paperless_billing,
        payment_method=row.payment_method,
        monthly_charges=float(row.monthly_charges),
        total_charges=float(row.total_charges) if row.total_charges is not None else None,
        churn=row.churn,
        probability=float(latest_pred.probability) if latest_pred else None,
        risk_band=latest_pred.risk_band if latest_pred else None,
        created_at=row.created_at,
    )
