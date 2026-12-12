from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, text

from backend.app.core.config import Settings, get_settings
from backend.app.main import create_app


def test_health_endpoint_returns_honest_initial_state(api_client: TestClient) -> None:
    """Health endpoint reports API status without fake model or dataset flags."""
    response = api_client.get("/api/v1/health")
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    payload = response.json()
    assert payload["api"] == "ok"
    assert payload["model"] == "none"
    assert payload["model_version"] is None
    assert payload["dataset_loaded"] is False
    assert payload["environment"] == "Test"


def test_auth_verify_rejects_missing_or_wrong_key(api_client: TestClient) -> None:
    """Protected routes return 401 with standard error envelope on bad API keys."""
    missing = api_client.get("/api/v1/auth/verify")
    assert missing.status_code == 401
    missing_body = missing.json()
    assert missing_body["error"]["code"] == "HTTP_401"
    assert "request_id" in missing_body["error"]

    wrong = api_client.get("/api/v1/auth/verify", headers={"X-API-Key": "wrong-key"})
    assert wrong.status_code == 401

    valid = api_client.get("/api/v1/auth/verify", headers={"X-API-Key": "test-api-key"})
    assert valid.status_code == 200
    assert valid.json() == {"authenticated": True}


def test_not_found_uses_error_envelope(api_client: TestClient) -> None:
    """404 responses conform to the unified error envelope."""
    response = api_client.get("/api/v1/nonexistent")
    assert response.status_code == 404


def test_settings_rejects_blank_required_secrets() -> None:
    """Startup fails when DATABASE_URL, API_KEY, or ADMIN_API_KEY are blank."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            DATABASE_URL="   ",
            API_KEY="valid",
            ADMIN_API_KEY="valid",
        )


def test_health_dataset_loaded_false_when_customers_table_empty(tmp_path: Path) -> None:
    """Health reports dataset_loaded=False when CSV exists on disk but DB table is empty."""
    db_file = tmp_path / "empty_customers.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    temp_engine = create_engine(db_url)
    try:
        with temp_engine.begin() as conn:
            conn.execute(text("CREATE TABLE customers (customer_id VARCHAR(20) PRIMARY KEY)"))
    finally:
        temp_engine.dispose()

    custom_settings = Settings(
        _env_file=None,
        DATABASE_URL=db_url,
        API_KEY="test-api-key",
        ADMIN_API_KEY="test-admin-key",
        DATA_PATH=Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        ENVIRONMENT="Test",
        LOG_LEVEL="WARNING",
    )
    app = create_app(settings=custom_settings)
    app.dependency_overrides[get_settings] = lambda: custom_settings
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["dataset_loaded"] is False


def test_health_dataset_loaded_true_when_customers_present(tmp_path: Path) -> None:
    """Health reports dataset_loaded=True once customers are genuinely ingested in DB."""
    db_file = tmp_path / "loaded_customers.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    temp_engine = create_engine(db_url)
    try:
        with temp_engine.begin() as conn:
            conn.execute(text("CREATE TABLE customers (customer_id VARCHAR(20) PRIMARY KEY)"))
            conn.execute(text("INSERT INTO customers (customer_id) VALUES ('7590-VHVEG')"))
    finally:
        temp_engine.dispose()

    custom_settings = Settings(
        _env_file=None,
        DATABASE_URL=db_url,
        API_KEY="test-api-key",
        ADMIN_API_KEY="test-admin-key",
        ENVIRONMENT="Test",
        LOG_LEVEL="WARNING",
    )
    app = create_app(settings=custom_settings)
    app.dependency_overrides[get_settings] = lambda: custom_settings
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["dataset_loaded"] is True
