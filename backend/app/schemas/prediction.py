from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

AddonOption = Literal["Yes", "No", "No internet service"]
ADDON_FIELDS = (
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
)


class PredictionRequest(BaseModel):
    """Validated prediction request supporting either customer_id lookup or explicit features."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str | None = Field(default=None, min_length=1, max_length=20)
    tenure: int | None = Field(default=None, ge=0, le=120)
    phone_service: Literal["Yes", "No"] | None = None
    multiple_lines: Literal["Yes", "No", "No phone service"] | None = None
    internet_service: Literal["DSL", "Fiber optic", "No"] | None = None
    online_security: AddonOption | None = None
    online_backup: AddonOption | None = None
    device_protection: AddonOption | None = None
    tech_support: AddonOption | None = None
    streaming_tv: AddonOption | None = None
    streaming_movies: AddonOption | None = None
    partner: Literal["Yes", "No"] | None = None
    dependents: Literal["Yes", "No"] | None = None
    contract: Literal["Month-to-month", "One year", "Two year"] | None = None
    paperless_billing: Literal["Yes", "No"] | None = None
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] | None = None
    monthly_charges: float | None = Field(default=None, ge=0)
    total_charges: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_mode_and_service_consistency(self) -> "PredictionRequest":
        feature_fields = [
            "tenure",
            "phone_service",
            "multiple_lines",
            "internet_service",
            *ADDON_FIELDS,
            "partner",
            "dependents",
            "contract",
            "paperless_billing",
            "payment_method",
            "monthly_charges",
        ]
        provided = [f for f in feature_fields if getattr(self, f) is not None]

        # Lookup-only mode: only customer_id supplied
        if self.customer_id is not None and not provided and self.total_charges is None:
            return self

        # Feature mode: require all feature fields
        missing = [f for f in feature_fields if getattr(self, f) is None]
        if missing:
            raise ValueError(
                "Missing required customer fields when scoring by features: "
                + ", ".join(missing)
            )

        if self.phone_service == "No" and self.multiple_lines != "No phone service":
            raise ValueError("multiple_lines must be 'No phone service' when phone_service is 'No'.")
        if self.phone_service == "Yes" and self.multiple_lines == "No phone service":
            raise ValueError("multiple_lines cannot be 'No phone service' when phone_service is 'Yes'.")

        if self.internet_service == "No":
            bad = [f for f in ADDON_FIELDS if getattr(self, f) != "No internet service"]
            if bad:
                raise ValueError(
                    "All internet add-ons must be 'No internet service' when internet_service is 'No'."
                )
        else:
            bad = [f for f in ADDON_FIELDS if getattr(self, f) == "No internet service"]
            if bad:
                raise ValueError(
                    "Internet add-ons cannot be 'No internet service' when internet_service is active."
                )

        if self.total_charges is None and self.tenure != 0:
            raise ValueError("total_charges may be null only when tenure is 0.")

        return self


class PredictionResponse(BaseModel):
    """Single customer prediction response."""

    prediction_id: UUID
    customer_id: str | None = None
    probability: float
    predicted_churn: bool
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    model_version: str
    created_at: datetime


class BatchPredictionItem(BaseModel):
    """Scored row inside a batch prediction response."""

    prediction_id: UUID
    customer_id: str | None
    probability: float
    predicted_churn: bool
    risk_band: Literal["low", "medium", "high"]


class BatchPredictionResponse(BaseModel):
    """Summary and results of a batch CSV scoring upload."""

    batch_id: UUID
    filename: str
    total_rows: int
    scored_rows: int
    rejected_rows: int
    errors: list[dict[str, Any]]
    results: list[BatchPredictionItem]
    model_version: str
    threshold: float
    created_at: datetime


class PredictionHistoryItem(BaseModel):
    """Single logged prediction entry for history table and exports."""

    prediction_id: UUID
    customer_id: str | None = None
    created_at: datetime
    probability: float
    threshold: float
    predicted_churn: bool
    risk_band: str
    risk_label: str
    model_version: str
    model_name: str
    source: str


class PredictionHistorySummary(BaseModel):
    """Aggregate metrics calculated strictly over stored matching prediction records."""

    total_predictions: int
    high_risk_predictions: int
    medium_risk_predictions: int
    low_risk_predictions: int
    avg_probability: float | None = None


class PredictionHistoryResponse(BaseModel):
    """Paginated prediction history response with charts and filter options."""

    summary: PredictionHistorySummary
    page: int
    page_size: int
    total_pages: int
    items: list[PredictionHistoryItem]
    available_model_versions: list[str]
    volume_over_time: list[dict[str, Any]]
    risk_distribution: list[dict[str, Any]]
    probability_histogram: list[dict[str, Any]]


class PredictionDetailResponse(BaseModel):
    """Complete prediction inspection record with customer inputs, SHAP, and recommendations."""

    prediction_id: UUID
    customer_id: str | None = None
    created_at: datetime
    probability: float
    threshold: float
    predicted_churn: bool
    risk_band: str
    risk_label: str
    model_version: str
    model_name: str
    source: str
    customer_info: dict[str, Any]
    shap_explanation: dict[str, Any] | None = None
    recommendations: list[dict[str, Any]] = []

