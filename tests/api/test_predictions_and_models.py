from collections.abc import Generator
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings, get_settings
from backend.app.db.base import Base
from backend.app.db.models import ModelVersion
from backend.app.db.session import get_db
from backend.app.main import create_app
from backend.app.services.dataset_service import ingest_csv_to_database
from ml.data import load_and_validate_csv
from ml.train import train_and_compare_models

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _sample_feature_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "tenure": 3,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "No",
        "partner": "No",
        "dependents": "No",
        "contract": "Month-to-month",
        "paperless_billing": "Yes",
        "payment_method": "Electronic check",
        "monthly_charges": 85.0,
        "total_charges": 255.0,
    }
    payload.update(overrides)
    return payload


@pytest.fixture()
def ml_api_client(tmp_path: Path) -> Generator[tuple[TestClient, list[str]], None, None]:
    """Provide a TestClient with real ingested rows and a trained active model."""
    db_file = tmp_path / "ml_api.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    # Subset of real Telco CSV for fast API integration testing
    ingested = load_and_validate_csv(REAL_CSV_PATH)
    raw_df = pd.read_csv(REAL_CSV_PATH)
    yes_sub = raw_df[raw_df["Churn"] == "Yes"].head(50)
    no_sub = raw_df[raw_df["Churn"] == "No"].head(50)
    sub_csv = tmp_path / "telco_sub.csv"
    pd.concat([yes_sub, no_sub], ignore_index=True).to_csv(sub_csv, index=False)

    sub_ingested = load_and_validate_csv(sub_csv)
    summary = train_and_compare_models(
        df=pd.DataFrame(sub_ingested.records),
        artifact_root=tmp_path / "artifacts",
        dataset_sha256=ingested.sha256,
        version_prefix="api_test",
        n_iter_override=1,
        cv_folds_override=2,
        model_keys=["logistic_regression", "lightgbm"],
    )

    with SessionTesting() as db:
        ingest_csv_to_database(db, csv_path=sub_csv, config_dir=Path("config"))
        for item in summary["models"]:
            db.add(
                ModelVersion(
                    name=item["name"],
                    algorithm=item["model_key"],
                    version=item["version"],
                    artifact_path=item["artifact_path"],
                    artifact_sha256=item["artifact_sha256"],
                    dataset_sha256=item["dataset_sha256"],
                    params=item["params"],
                    metrics=item["metrics"],
                    threshold=Decimal(str(item["threshold"])),
                    output_space=item["output_space"],
                    is_active=bool(item["is_active"]),
                )
            )
        db.commit()

    custom_settings = Settings(
        _env_file=None,
        DATABASE_URL=db_url,
        API_KEY="test-api-key",
        ADMIN_API_KEY="test-admin-key",
        DATA_PATH=sub_csv,
        CONFIG_DIR=Path("config"),
        MODEL_DIR=tmp_path / "artifacts",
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

    sample_ids = [r["customer_id"] for r in sub_ingested.records[:2]]
    try:
        with TestClient(app) as client:
            yield client, sample_ids
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_prediction_returns_503_when_no_active_model(tmp_path: Path) -> None:
    """Prediction endpoint returns 503 when no model version is active."""
    db_file = tmp_path / "no_model.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    custom_settings = Settings(
        _env_file=None,
        DATABASE_URL=db_url,
        API_KEY="test-api-key",
        ADMIN_API_KEY="test-admin-key",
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
            resp = client.post(
                "/api/v1/predictions",
                headers={"X-API-Key": "test-api-key"},
                json=_sample_feature_payload(),
            )
            assert resp.status_code == 503
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_single_and_batch_predictions_and_validation(
    ml_api_client: tuple[TestClient, list[str]],
) -> None:
    """Single and batch prediction endpoints validate inputs, score via pipeline, and persist."""
    client, sample_ids = ml_api_client
    headers = {"X-API-Key": "test-api-key"}

    health = client.get("/api/v1/health").json()
    assert health["model"] == "ready"
    assert health["model_version"] is not None

    # 1. Feature-based prediction
    resp = client.post("/api/v1/predictions", headers=headers, json=_sample_feature_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}
    assert body["model_version"] == health["model_version"]

    # 2. Lookup by customer_id
    by_id = client.post(
        "/api/v1/predictions", headers=headers, json={"customer_id": sample_ids[0]}
    )
    assert by_id.status_code == 200
    assert by_id.json()["customer_id"] == sample_ids[0]

    # 3. Missing customer_id -> 404
    missing = client.post(
        "/api/v1/predictions", headers=headers, json={"customer_id": "NO-SUCH-ID"}
    )
    assert missing.status_code == 404

    # 4. Contradictory service fields & extra fields -> 422
    bad_service = client.post(
        "/api/v1/predictions",
        headers=headers,
        json=_sample_feature_payload(phone_service="No", multiple_lines="Yes"),
    )
    assert bad_service.status_code == 422

    bad_total = client.post(
        "/api/v1/predictions",
        headers=headers,
        json=_sample_feature_payload(tenure=5, total_charges=None),
    )
    assert bad_total.status_code == 422

    extra_field = client.post(
        "/api/v1/predictions",
        headers=headers,
        json=_sample_feature_payload(unexpected_col="hack"),
    )
    assert extra_field.status_code == 422

    # 5. Batch CSV upload with 1 valid row and 1 invalid row
    csv_content = (
        "customerID,tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,"
        "OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Partner,"
        "Dependents,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges\n"
        f"{sample_ids[1]},0,Yes,No,DSL,Yes,No,No,No,No,No,Yes,No,Month-to-month,Yes,Electronic check,45.0, \n"
        "BAD-ROW,4,No,Yes,DSL,Yes,No,No,No,No,No,Yes,No,Month-to-month,Yes,Electronic check,45.0,180.0\n"
    ).encode("utf-8")
    batch_resp = client.post(
        "/api/v1/predictions/batch",
        headers=headers,
        files={"file": ("batch.csv", csv_content, "text/csv")},
    )
    assert batch_resp.status_code == 200
    batch_body = batch_resp.json()
    assert batch_body["total_rows"] == 2
    assert batch_body["scored_rows"] == 1
    assert batch_body["rejected_rows"] == 1
    assert len(batch_body["results"]) == 1


def test_models_list_evaluation_and_admin_activation(
    ml_api_client: tuple[TestClient, list[str]],
) -> None:
    """Models endpoints return comparison metrics, threshold previews, and require admin to activate."""
    client, _ = ml_api_client
    headers = {"X-API-Key": "test-api-key"}
    admin_headers = {"X-API-Key": "test-admin-key"}

    models_resp = client.get("/api/v1/models", headers=headers)
    assert models_resp.status_code == 200
    models = models_resp.json()["models"]
    assert len(models) == 2

    target_model = next(m for m in models if not m["is_active"])
    eval_resp = client.get(
        f"/api/v1/models/{target_model['id']}/evaluation",
        params={"threshold": 0.40},
        headers=headers,
    )
    assert eval_resp.status_code == 200
    eval_body = eval_resp.json()
    assert eval_body["evaluated_threshold"] == 0.4
    assert "confusion_matrix" in eval_body["test_metrics"]
    assert "curves" in eval_body["test_metrics"]

    # Standard API key cannot activate
    forbidden = client.post(f"/api/v1/models/{target_model['id']}/activate", headers=headers)
    assert forbidden.status_code == 401

    # Admin key activates
    activated = client.post(
        f"/api/v1/models/{target_model['id']}/activate", headers=admin_headers
    )
    assert activated.status_code == 200
    assert activated.json()["is_active"] is True
