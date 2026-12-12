from collections.abc import Generator
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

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
from ml.predict import (
    assign_risk_band,
    load_verified_pipeline,
    predict_dataframe,
    resolve_positive_class_index,
)
from ml.train import train_and_compare_models

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _build_client(
    tmp_path: Path, *, with_data_and_model: bool
) -> tuple[TestClient, object, list[str]]:
    db_file = tmp_path / "hist_mon.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    sub_csv = tmp_path / "telco_hm.csv"
    pred_ids: list[str] = []

    if with_data_and_model:
        raw_df = pd.read_csv(REAL_CSV_PATH)
        pd.concat(
            [raw_df[raw_df["Churn"] == "Yes"].head(50), raw_df[raw_df["Churn"] == "No"].head(50)],
            ignore_index=True,
        ).to_csv(sub_csv, index=False)
        ingested = load_and_validate_csv(sub_csv)

        with SessionTesting() as db:
            ingest_csv_to_database(db, csv_path=sub_csv, config_dir=Path("config"))
            summary = train_and_compare_models(
                df=pd.DataFrame(ingested.records),
                artifact_root=tmp_path / "artifacts",
                dataset_sha256=ingested.sha256,
                version_prefix="hm_test",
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

            pipe = load_verified_pipeline(Path(item["artifact_path"]), item["artifact_sha256"])
            preds = predict_dataframe(
                pipe,
                pd.DataFrame(ingested.records),
                threshold=float(item["threshold"]),
                medium_cutoff=0.30,
                high_cutoff=0.60,
            )
            for idx, (row, scored) in enumerate(zip(ingested.records, preds)):
                p = Prediction(
                    customer_id=row["customer_id"],
                    model_version_id=mv.id,
                    batch_id=None,
                    source="single" if idx < 5 else "baseline",
                    input=row,
                    probability=Decimal(f"{scored['probability']:.5f}"),
                    threshold=Decimal(f"{item['threshold']:.4f}"),
                    predicted_churn=bool(scored["predicted_churn"]),
                    risk_band=assign_risk_band(scored["probability"], 0.30, 0.60),
                )
                db.add(p)
                db.flush()
                pred_ids.append(str(p.id))
            db.commit()

    settings = Settings(
        _env_file=None,
        DATABASE_URL=db_url,
        API_KEY="test-api-key",
        ADMIN_API_KEY="test-admin-key",
        DATA_PATH=sub_csv if with_data_and_model else REAL_CSV_PATH,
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
    return TestClient(app), engine, pred_ids


@pytest.fixture()
def populated_client(tmp_path: Path) -> Generator[tuple[TestClient, list[str]], None, None]:
    client, engine, pred_ids = _build_client(tmp_path, with_data_and_model=True)
    try:
        with client:
            yield client, pred_ids
    finally:
        client.app.dependency_overrides.clear()
        engine.dispose()


def test_history_and_monitoring_empty_state_and_auth(tmp_path: Path) -> None:
    """Empty DB returns honest zero metrics/alerts without fabricating data and enforces auth."""
    client, engine, _ = _build_client(tmp_path, with_data_and_model=False)
    headers = {"X-API-Key": "test-api-key"}
    try:
        with client:
            assert client.get("/api/v1/predictions/history").status_code == 401
            assert client.get("/api/v1/monitoring").status_code == 401
            assert client.post("/api/v1/monitoring/run").status_code == 401

            hist_resp = client.get("/api/v1/predictions/history", headers=headers)
            assert hist_resp.status_code == 200
            h_body = hist_resp.json()
            assert h_body["summary"]["total_predictions"] == 0
            assert h_body["summary"]["avg_probability"] is None
            assert h_body["items"] == []

            mon_resp = client.get("/api/v1/monitoring", headers=headers)
            assert mon_resp.status_code == 200
            m_body = mon_resp.json()
            assert m_body["model_info"]["has_active_model"] is False
            assert m_body["data_quality"]["validation_status"] == "No Data"
            assert m_body["drift"]["available"] is False
            alert_codes = {a["code"] for a in m_body["alerts"]}
            assert "NO_ACTIVE_MODEL" in alert_codes
            assert "NO_DATASET" in alert_codes

            assert client.post("/api/v1/monitoring/run", headers=headers).status_code == 503
    finally:
        client.app.dependency_overrides.clear()
        engine.dispose()


def test_prediction_history_filters_pagination_export_and_detail(
    populated_client: tuple[TestClient, list[str]],
) -> None:
    """History supports SQL pagination, filters, detail view with SHAP/recommendations, and CSV export."""
    client, pred_ids = populated_client
    headers = {"X-API-Key": "test-api-key"}

    full = client.get("/api/v1/predictions/history?page=1&page_size=20", headers=headers)
    assert full.status_code == 200
    body = full.json()
    s = body["summary"]
    assert s["total_predictions"] == 100
    assert (
        s["high_risk_predictions"] + s["medium_risk_predictions"] + s["low_risk_predictions"]
        == 100
    )
    assert body["total_pages"] == 5
    assert len(body["items"]) == 20
    assert sum(b["count"] for b in body["probability_histogram"]) == 100

    # Risk category filter + export parity
    high_only = client.get("/api/v1/predictions/history?risk_band=high", headers=headers).json()
    assert high_only["summary"]["total_predictions"] == s["high_risk_predictions"]
    assert all(item["risk_band"] == "high" for item in high_only["items"])

    exported = client.get("/api/v1/predictions/history/export?risk_band=high", headers=headers)
    assert exported.status_code == 200
    assert len(exported.json()) == s["high_risk_predictions"]

    # Customer ID search filter
    sample_cid = body["items"][0]["customer_id"]
    searched = client.get(f"/api/v1/predictions/history?search={sample_cid}", headers=headers).json()
    assert searched["summary"]["total_predictions"] >= 1
    assert all(sample_cid in item["customer_id"] for item in searched["items"])

    # Trigger SHAP + Retention on one prediction and verify detail endpoint returns both
    target_pid = pred_ids[0]
    assert client.get(f"/api/v1/predictions/{target_pid}/explanation", headers=headers).status_code == 200
    assert (
        client.post(
            "/api/v1/recommendations/generate",
            headers=headers,
            json={"prediction_id": target_pid},
        ).status_code
        == 200
    )

    detail = client.get(f"/api/v1/predictions/{target_pid}", headers=headers)
    assert detail.status_code == 200
    d_body = detail.json()
    assert d_body["prediction_id"] == target_pid
    assert d_body["shap_explanation"] is not None
    assert "customer_info" in d_body
    assert client.get(f"/api/v1/predictions/{uuid4()}", headers=headers).status_code == 404


def test_monitoring_overview_and_snapshot_persistence(
    populated_client: tuple[TestClient, list[str]],
) -> None:
    """Monitoring exposes real metadata, distinct CV/OOF/Test metrics, DQ, and persists snapshots."""
    client, _ = populated_client
    headers = {"X-API-Key": "test-api-key"}

    mon = client.get("/api/v1/monitoring?window_days=30", headers=headers)
    assert mon.status_code == 200
    body = mon.json()

    assert body["model_info"]["has_active_model"] is True
    assert body["model_info"]["checksum_valid"] is True
    assert body["model_info"]["status"] == "verified"
    assert body["performance"]["available"] is True
    assert "roc_auc" in body["performance"]["test_metrics"]
    assert "pr_auc" in body["performance"]["oof_metrics"]
    assert body["predictions"]["total_predictions"] == 100
    assert body["predictions"]["live_predictions_count"] == 5
    assert body["data_quality"]["total_customers"] == 100
    assert body["data_quality"]["validation_status"] == "Healthy"
    assert body["drift"]["available"] is False  # 5 live samples < 100 minimum

    run_resp = client.post("/api/v1/monitoring/run", headers=headers, json={"window_days": 30})
    assert run_resp.status_code == 200
    assert run_resp.json()["sample_size"] == 5
    assert run_resp.json()["status"] == "insufficient_data"

    reports = client.get("/api/v1/monitoring/reports", headers=headers)
    assert reports.status_code == 200
    assert len(reports.json()) == 1


def test_resolve_positive_class_index_handles_reversed_classes() -> None:
    """Churn probability selection must always inspect classes_ rather than assuming index 1."""

    class _DummyModel:
        def __init__(self, classes: list[object]) -> None:
            self.classes_ = classes

    assert resolve_positive_class_index(_DummyModel([0, 1])) == 1
    assert resolve_positive_class_index(_DummyModel([1, 0])) == 0
    assert resolve_positive_class_index(_DummyModel(["Yes", "No"])) == 0
    assert resolve_positive_class_index(_DummyModel(["No", "Yes"])) == 1


def test_prediction_to_history_exact_parity_and_immutability(
    populated_client: tuple[TestClient, list[str]],
) -> None:
    """Saved predictions appear in history & detail verbatim and are never mutated afterwards."""
    client, _ = populated_client
    headers = {"X-API-Key": "test-api-key"}
    admin_headers = {"X-API-Key": "test-admin-key"}

    cust_id_1 = client.get("/api/v1/customers?page=1&page_size=2", headers=headers).json()["items"][0][
        "customer_id"
    ]

    # Prediction 1: lookup existing customer_id cleanly
    r1 = client.post("/api/v1/predictions", headers=headers, json={"customer_id": cust_id_1})
    assert r1.status_code == 200
    p1 = r1.json()

    # Verify in Prediction History (?source=single) immediately
    h1 = client.get("/api/v1/predictions/history?source=single&page=1&page_size=25", headers=headers).json()
    matched1 = next(item for item in h1["items"] if item["prediction_id"] == p1["prediction_id"])
    assert matched1["customer_id"] == cust_id_1
    assert matched1["probability"] == p1["probability"]
    assert matched1["predicted_churn"] == p1["predicted_churn"]
    assert matched1["risk_band"] == p1["risk_band"]
    assert matched1["model_version"] == p1["model_version"]

    # Detail view matches history table verbatim
    d1 = client.get(f"/api/v1/predictions/{p1['prediction_id']}", headers=headers).json()
    assert d1["probability"] == p1["probability"]
    assert d1["predicted_churn"] == p1["predicted_churn"]
    assert d1["risk_band"] == p1["risk_band"]
    assert d1["model_version"] == p1["model_version"]

    # Prediction 2: submit custom edited features linked to cust_id_1 (what-if scenario)
    edited_payload = {
        "customer_id": cust_id_1,
        "tenure": 60,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "No",
        "online_security": "No internet service",
        "online_backup": "No internet service",
        "device_protection": "No internet service",
        "tech_support": "No internet service",
        "streaming_tv": "No internet service",
        "streaming_movies": "No internet service",
        "partner": "Yes",
        "dependents": "Yes",
        "contract": "Two year",
        "paperless_billing": "No",
        "payment_method": "Bank transfer (automatic)",
        "monthly_charges": 20.0,
        "total_charges": 1200.0,
    }
    r2 = client.post("/api/v1/predictions", headers=headers, json=edited_payload)
    assert r2.status_code == 200
    p2 = r2.json()
    assert p2["prediction_id"] != p1["prediction_id"]

    # Detail view for p2 must show the exact edited input snapshot (tenure=60, Two year), NOT Customer table row
    d2 = client.get(f"/api/v1/predictions/{p2['prediction_id']}", headers=headers).json()
    assert d2["probability"] == p2["probability"]
    assert d2["risk_band"] == p2["risk_band"]
    assert d2["customer_info"]["tenure"] == 60
    assert d2["customer_info"]["contract"] == "Two year"

    # Mutating risk thresholds or generating retention actions must NOT overwrite p1 or p2 history
    assert (
        client.put(
            "/api/v1/recommendations/thresholds",
            headers=admin_headers,
            json={"medium_cutoff": 0.15, "high_cutoff": 0.25},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/recommendations/generate",
            headers=headers,
            json={"prediction_id": p1["prediction_id"]},
        ).status_code
        == 200
    )

    h_after = client.get(
        "/api/v1/predictions/history?source=single&page=1&page_size=25", headers=headers
    ).json()
    m1_after = next(item for item in h_after["items"] if item["prediction_id"] == p1["prediction_id"])
    m2_after = next(item for item in h_after["items"] if item["prediction_id"] == p2["prediction_id"])
    assert m1_after["probability"] == p1["probability"]
    assert m1_after["risk_band"] == p1["risk_band"]
    assert m1_after["predicted_churn"] == p1["predicted_churn"]
    assert m2_after["probability"] == p2["probability"]
    assert m2_after["risk_band"] == p2["risk_band"]
