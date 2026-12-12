import os
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings, get_settings
from backend.app.main import create_app


@pytest.fixture()
def test_settings() -> Settings:
    """Provide isolated test settings without touching production .env."""
    return Settings(
        DATABASE_URL="sqlite:///:memory:",
        API_KEY="test-api-key",
        ADMIN_API_KEY="test-admin-key",
        CORS_ORIGINS="http://localhost:8501",
        ENVIRONMENT="Test",
        LOG_LEVEL="WARNING",
    )


@pytest.fixture()
def api_client(test_settings: Settings) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired with test settings."""
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def _clean_env_override() -> Generator[None, None, None]:
    """Ensure API tests have deterministic env defaults when needed."""
    os.environ.setdefault("API_KEY", "test-api-key")
    yield
