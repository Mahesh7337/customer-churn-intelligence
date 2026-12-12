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


@pytest.fixture()
def explain_api_client(tmp_path: Path) -> Generator[tuple[TestClient, list[str]], None, None]:
    """Provide TestClient with ingested customers and an active trained Logistic Regression model."""
    db_file = tmp_path / "explain_api.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    raw_df = pd.read_csv(REAL_CSV_PATH)
    sub_csv = tmp_path / "telco_explain.csv"
    pd.concat(
        [raw_df[raw_df["Churn"] == "Yes"].head(50), raw_df[raw_df["Churn"] == "No"].head(50)],
        ignore_index=True,
    ).to_csv(sub_csv, index=False)

    sub_ingested = load_and_validate_csv(sub_csv)
    summary = train_and_compare_models(
        df=pd.DataFrame(sub_ingested.records),
        artifact_root=tmp_path / "artifacts",
        dataset_sha256=sub_ingested.sha256,
        version_prefix="explain_test",
        n_iter_override=1,
        cv_folds_override=2,
        model_keys=["logistic_regression"],
    )

    with SessionTesting() as db:
        ingest_csv_to_database(db, csv_path=sub_csv, config_dir=Path("config"))
        item = summary["models"][0]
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
                is_active=True,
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

    customer_ids = [r["customer_id"] for r in sub_ingested.records[:3]]
    try:
        with TestClient(app) as client:
            yield client, customer_ids
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_explain_endpoints_require_auth_and_handle_missing_records(
    explain_api_client: tuple[TestClient, list[str]],
) -> None:
    """Explain endpoints enforce API key auth and return 404 for unknown IDs."""
    client, _ = explain_api_client
    headers = {"X-API-Key": "test-api-key"}

    assert client.get("/api/v1/explain/global").status_code == 401
    assert client.get("/api/v1/explain/customer/7590-VHVEG").status_code == 401

    assert client.get("/api/v1/explain/global?model_version=missing", headers=headers).status_code == 404
    assert client.get("/api/v1/explain/customer/UNKNOWN-999", headers=headers).status_code == 404
    assert (
        client.get(
            "/api/v1/predictions/00000000-0000-0000-0000-000000000000/explanation",
            headers=headers,
        ).status_code
        == 404
    )


def test_global_and_cached_local_shap_explanations(
    explain_api_client: tuple[TestClient, list[str]],
) -> None:
    """Global SHAP computes once and caches artifacts; local SHAP caches in explanations table."""
    client, customer_ids = explain_api_client
    headers = {"X-API-Key": "test-api-key"}

    global_resp = client.get("/api/v1/explain/global", headers=headers)
    assert global_resp.status_code == 200
    g_body = global_resp.json()
    assert g_body["explainer_type"] == "LinearExplainer"
    assert g_body["output_space"] == "log-odds"
    assert len(g_body["importance"]) > 0
    assert len(g_body["beeswarm_points"]) > 0
    assert len(g_body["dependence"]) > 0

    # First customer explanation computes and caches in DB
    cid = customer_ids[0]
    first_local = client.get(f"/api/v1/explain/customer/{cid}", headers=headers)
    assert first_local.status_code == 200
    l1 = first_local.json()
    assert l1["customer_id"] == cid
    assert 0.0 <= l1["probability"] <= 1.0
    assert l1["risk_band"] in {"low", "medium", "high"}
    assert l1["cached"] is False
    assert len(l1["contributions"]) > 0
    assert len(l1["plain_language_factors"]) > 0

    # Second call via prediction_id returns cached=True without recalculating
    pred_id = l1["prediction_id"]
    second_local = client.get(f"/api/v1/predictions/{pred_id}/explanation", headers=headers)
    assert second_local.status_code == 200
    l2 = second_local.json()
    assert l2["prediction_id"] == pred_id
    assert l2["cached"] is True
    assert l2["contributions"] == l1["contributions"]
