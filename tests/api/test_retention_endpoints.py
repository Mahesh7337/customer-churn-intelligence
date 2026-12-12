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
from backend.app.db.models import ModelVersion, Prediction
from backend.app.db.session import get_db
from backend.app.main import create_app
from backend.app.services.dataset_service import ingest_csv_to_database
from ml.data import load_and_validate_csv
from ml.predict import assign_risk_band, load_verified_pipeline, predict_dataframe
from ml.train import train_and_compare_models

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _build_base_app(
    tmp_path: Path, *, seed_data: bool = False, seed_model_and_scores: bool = False
) -> tuple[TestClient, sessionmaker, object, list[str]]:
    db_file = tmp_path / "retention_api.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    sub_csv = tmp_path / "telco_ret.csv"
    sample_ids: list[str] = []

    if seed_data:
        raw_df = pd.read_csv(REAL_CSV_PATH)
        pd.concat(
            [raw_df[raw_df["Churn"] == "Yes"].head(50), raw_df[raw_df["Churn"] == "No"].head(50)],
            ignore_index=True,
        ).to_csv(sub_csv, index=False)
        ingested = load_and_validate_csv(sub_csv)
        sample_ids = [r["customer_id"] for r in ingested.records if r["churn"] is False][:5]

        with SessionTesting() as db:
            ingest_csv_to_database(db, csv_path=sub_csv, config_dir=Path("config"))

            if seed_model_and_scores:
                summary = train_and_compare_models(
                    df=pd.DataFrame(ingested.records),
                    artifact_root=tmp_path / "artifacts",
                    dataset_sha256=ingested.sha256,
                    version_prefix="ret_test",
                    n_iter_override=1,
                    cv_folds_override=2,
                    model_keys=["logistic_regression"],
                )
                item = summary["models"][0]
                mv = ModelVersion(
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
                db.add(mv)
                db.flush()

                pipe = load_verified_pipeline(
                    Path(item["artifact_path"]), item["artifact_sha256"]
                )
                preds = predict_dataframe(
                    pipe,
                    pd.DataFrame(ingested.records),
                    threshold=float(item["threshold"]),
                    medium_cutoff=0.30,
                    high_cutoff=0.60,
                )
                for row, scored in zip(ingested.records, preds):
                    db.add(
                        Prediction(
                            customer_id=row["customer_id"],
                            model_version_id=mv.id,
                            batch_id=None,
                            source="baseline",
                            input=row,
                            probability=Decimal(f"{scored['probability']:.5f}"),
                            threshold=Decimal(f"{item['threshold']:.4f}"),
                            predicted_churn=bool(scored["predicted_churn"]),
                            risk_band=assign_risk_band(scored["probability"], 0.30, 0.60),
                        )
                    )
                db.commit()

    settings = Settings(
        _env_file=None,
        DATABASE_URL=db_url,
        API_KEY="test-api-key",
        ADMIN_API_KEY="test-admin-key",
        DATA_PATH=sub_csv if seed_data else Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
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

    app = create_app(settings=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)
    return client, SessionTesting, engine, sample_ids


@pytest.fixture()
def retention_api_client(tmp_path: Path) -> Generator[tuple[TestClient, list[str]], None, None]:
    client, _, engine, sample_ids = _build_base_app(
        tmp_path, seed_data=True, seed_model_and_scores=True
    )
    try:
        with client:
            yield client, sample_ids
    finally:
        client.app.dependency_overrides.clear()
        engine.dispose()


def test_missing_model_and_predictions_are_handled_honestly(tmp_path: Path) -> None:
    """Without an active model or predictions, retention endpoints return 503/404 cleanly."""
    client, _, engine, _ = _build_base_app(tmp_path, seed_data=True, seed_model_and_scores=False)
    headers = {"X-API-Key": "test-api-key"}
    try:
        with client:
            assert client.post("/api/v1/recommendations/generate").status_code == 401
            resp = client.post("/api/v1/recommendations/generate", headers=headers)
            assert resp.status_code == 503
            assert "No active churn prediction model" in str(resp.json())
    finally:
        client.app.dependency_overrides.clear()
        engine.dispose()


def test_retention_generate_queue_filters_lookup_status_and_thresholds(
    retention_api_client: tuple[TestClient, list[str]],
) -> None:
    """Full lifecycle: generate queue, sort by priority, lookup customer, update status & thresholds."""
    client, _ = retention_api_client
    headers = {"X-API-Key": "test-api-key"}
    admin_headers = {"X-API-Key": "test-admin-key"}

    assert client.get("/api/v1/recommendations").status_code == 401
    assert client.get("/api/v1/rules").status_code == 401

    gen_resp = client.post("/api/v1/recommendations/generate", headers=headers)
    assert gen_resp.status_code == 200
    gen = gen_resp.json()
    assert gen["evaluated_predictions"] == 50
    assert gen["eligible_risk_predictions"] + gen["low_risk_skipped"] == 50
    assert gen["recommendations_created"] > 0

    queue_resp = client.get("/api/v1/recommendations?page=1&page_size=25", headers=headers)
    assert queue_resp.status_code == 200
    queue = queue_resp.json()
    assert queue["queued_customers"] == gen["eligible_risk_predictions"]
    groups = queue["customer_groups"]
    scores = [g["priority_score"] for g in groups]
    assert scores == sorted(scores, reverse=True)
    assert len(groups[0]["actions"]) <= 3

    # Lookup top queued customer (also test missing customer returns 404)
    top_cid = groups[0]["customer_id"]
    cust_resp = client.get(f"/api/v1/recommendations/customer/{top_cid}", headers=headers)
    assert cust_resp.status_code == 200
    assert cust_resp.json()["customer_id"] == top_cid
    assert client.get("/api/v1/recommendations/customer/MISSING-000", headers=headers).status_code == 404

    # Workflow status transitions
    rec_id = groups[0]["actions"][0]["id"]
    invalid_patch = client.patch(
        f"/api/v1/recommendations/{rec_id}",
        headers=headers,
        json={"status": "retained"},
    )
    assert invalid_patch.status_code == 422

    ok_patch = client.patch(
        f"/api/v1/recommendations/{rec_id}",
        headers=headers,
        json={"status": "accepted", "owner": "Retention Lead", "notes": "Calling tomorrow"},
    )
    assert ok_patch.status_code == 200
    assert ok_patch.json()["status"] == "accepted"
    assert ok_patch.json()["owner"] == "Retention Lead"

    # Rules listing and admin toggle
    rules_resp = client.get("/api/v1/rules", headers=headers)
    assert rules_resp.status_code == 200
    assert len(rules_resp.json()["rules"]) == 7

    # Risk thresholds update requires admin key
    assert (
        client.put(
            "/api/v1/recommendations/thresholds",
            headers=headers,
            json={"medium_cutoff": 0.25, "high_cutoff": 0.55},
        ).status_code
        == 401
    )
    thresh_resp = client.put(
        "/api/v1/recommendations/thresholds",
        headers=admin_headers,
        json={"medium_cutoff": 0.25, "high_cutoff": 0.55},
    )
    assert thresh_resp.status_code == 200
    assert thresh_resp.json() == {"medium_cutoff": 0.25, "high_cutoff": 0.55}

    get_thresh = client.get("/api/v1/recommendations/thresholds", headers=headers)
    assert get_thresh.status_code == 200
    assert get_thresh.json() == {"medium_cutoff": 0.25, "high_cutoff": 0.55}
