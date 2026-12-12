from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response schema for the /api/v1/health endpoint."""

    status: Literal["ok", "degraded"]
    api: Literal["ok"]
    database: Literal["connected", "unreachable"]
    database_dialect: str
    model: Literal["ready", "none"]
    model_version: str | None
    dataset_loaded: bool
    environment: str
    timestamp: datetime
