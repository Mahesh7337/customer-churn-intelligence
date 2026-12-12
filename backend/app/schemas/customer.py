from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class CustomerSummary(BaseModel):
    """Customer row returned in paginated list responses."""

    model_config = ConfigDict(from_attributes=True)

    customer_id: str
    gender: str
    senior_citizen: bool
    tenure: int
    contract: str
    internet_service: str
    payment_method: str
    monthly_charges: float
    total_charges: float | None
    churn: bool | None
    probability: float | None = None
    risk_band: Literal["low", "medium", "high"] | None = None


class CustomerDetail(CustomerSummary):
    """Full customer attributes for detail drawer inspection."""

    partner: str
    dependents: str
    phone_service: str
    multiple_lines: str
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str
    paperless_billing: str
    created_at: datetime


class CustomerListResponse(BaseModel):
    """Paginated customer register payload."""

    items: list[CustomerSummary]
    total: int
    page: int
    page_size: int
