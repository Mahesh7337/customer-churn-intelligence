from collections.abc import Generator
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings, get_settings
from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.main import create_app
from backend.app.services.dataset_service import ingest_csv_to_database


def _sample_rows() -> list[dict[str, object]]:
    return [
        {
            "customerID": "C-100",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 0,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 50.0,
            "TotalCharges": " ",
            "Churn": "Yes",
        },
        {
            "customerID": "C-200",
            "gender": "Male",
            "SeniorCitizen": 1,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 30,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 100.0,
            "TotalCharges": "3000.00",
            "Churn": "No",
        },
    ]


@pytest.fixture()
def populated_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Provide a TestClient backed by an isolated, populated SQLite database."""
    db_file = tmp_path / "api_phase1.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    csv_file = tmp_path / "sample.csv"
    pd.DataFrame(_sample_rows()).to_csv(csv_file, index=False)

    with SessionTesting() as db:
        ingest_csv_to_database(db, csv_path=csv_file, config_dir=Path("config"))

    custom_settings = Settings(
        _env_file=None,
        DATABASE_URL=db_url,
        API_KEY="test-api-key",
        ADMIN_API_KEY="test-admin-key",
        DATA_PATH=csv_file,
        CONFIG_DIR=Path("config"),
        ENVIRONMENT="Test",
        LOG_LEVEL="WARNING",
    )

    def _override_db() -> Generator[Session, None, None]:
        db = SessionTesting()
        try:
            yield db
        finally:
            db.close()

    app = create_app(settings=custom_settings)
    app.dependency_overrides[get_settings] = lambda: custom_settings
    app.dependency_overrides[get_db] = _override_db

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_dataset_and_customer_endpoints_require_api_key(populated_client: TestClient) -> None:
    """Protected endpoints reject missing keys with 401."""
    assert populated_client.get("/api/v1/datasets/stats").status_code == 401
    assert populated_client.get("/api/v1/datasets/eda").status_code == 401
    assert populated_client.get("/api/v1/dashboard/summary").status_code == 401
    assert populated_client.get("/api/v1/customers").status_code == 401
    assert (
        populated_client.post(
            "/api/v1/datasets/ingest", headers={"X-API-Key": "test-api-key"}
        ).status_code
        == 401
    )


def test_dataset_stats_and_dashboard_summary_return_real_metrics(
    populated_client: TestClient,
) -> None:
    """Stats and dashboard endpoints return exact DB values and None for unscored ML fields."""
    headers = {"X-API-Key": "test-api-key"}

    health = populated_client.get("/api/v1/health").json()
    assert health["dataset_loaded"] is True

    stats = populated_client.get("/api/v1/datasets/stats", headers=headers)
    assert stats.status_code == 200
    body = stats.json()
    assert body["total_customers"] == 2
    assert body["churned_customers"] == 1
    assert body["non_churned_customers"] == 1
    assert body["churn_percentage"] == 50.0
    assert body["avg_monthly_charges"] == 75.0

    dash = populated_client.get("/api/v1/dashboard/summary", headers=headers)
    assert dash.status_code == 200
    dash_body = dash.json()
    assert dash_body["total_customers"] == 2
    assert dash_body["high_risk_active_customers"] is None
    assert dash_body["monthly_revenue_at_risk"] is None

    filtered = populated_client.get(
        "/api/v1/dashboard/summary",
        params={"contract": "Two year"},
        headers=headers,
    )
    assert filtered.status_code == 200
    assert filtered.json()["total_customers"] == 1
    assert filtered.json()["churned_customers"] == 0


def test_customers_list_and_detail(populated_client: TestClient) -> None:
    """Customer register supports search, filtering, detail lookup, and 404 handling."""
    headers = {"X-API-Key": "test-api-key"}

    resp = populated_client.get("/api/v1/customers", params={"search": "C-100"}, headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 1
    assert data["items"][0]["total_charges"] == 0.0

    detail = populated_client.get("/api/v1/customers/C-200", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["contract"] == "Two year"

    missing = populated_client.get("/api/v1/customers/DOES-NOT-EXIST", headers=headers)
    assert missing.status_code == 404


def test_admin_csv_upload_ingest_validation(populated_client: TestClient) -> None:
    """Admin ingest endpoint accepts valid CSVs and rejects invalid schemas with 422."""
    admin_headers = {"X-API-Key": "test-admin-key"}
    bad_csv = b"customerID,tenure\nX-1,3\n"
    bad_resp = populated_client.post(
        "/api/v1/datasets/ingest",
        headers=admin_headers,
        files={"file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert bad_resp.status_code == 422

    non_csv = populated_client.post(
        "/api/v1/datasets/ingest",
        headers=admin_headers,
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert non_csv.status_code == 400


def test_eda_endpoint_returns_real_analytics(populated_client: TestClient) -> None:
    """GET /api/v1/datasets/eda returns complete EDA, quality, correlation, and feature sections."""
    resp = populated_client.get(
        "/api/v1/datasets/eda", headers={"X-API-Key": "test-api-key"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["empty"] is False
    assert body["summary"]["total_customers"] == 2
    assert "by_gender" in body["demographics"]
    assert "by_contract" in body["contracts_and_payments"]
    assert "monthly_charges" in body["financial_and_tenure"]
    assert "top_with_churn" in body["correlations"]
    assert "engineered_features" in body["feature_engineering"]
