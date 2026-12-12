import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from backend.app.core.config import Settings, get_settings


def _constant_time_match(provided: str | None, expected: str) -> bool:
    """Compare API keys using constant-time equality."""
    if not provided:
        return False
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def require_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    settings: Settings = Depends(get_settings),
) -> str:
    """Validate standard or admin API key from X-API-Key header."""
    if _constant_time_match(x_api_key, settings.api_key) or _constant_time_match(
        x_api_key, settings.admin_api_key
    ):
        return x_api_key or ""
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key.",
    )


def require_admin_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    settings: Settings = Depends(get_settings),
) -> str:
    """Validate admin API key from X-API-Key header."""
    if _constant_time_match(x_api_key, settings.admin_api_key):
        return x_api_key or ""
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Admin API key required.",
    )
