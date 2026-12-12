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

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


@pytest.fixture()
def seg_api_client(tmp_path: Path) -> Generator[tuple[TestClient, list[str]], None, None]:
    """Provide TestClient with ingested customers and empty segmentation tables."""
    db_file = tmp_path / "seg_api.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    raw_df = pd.read_csv(REAL_CSV_PATH)
    sub_csv = tmp_path / "telco_seg.csv"
    pd.concat(
        [raw_df[raw_df["Churn"] == "Yes"].head(75), raw_df[raw_df["Churn"] == "No"].head(75)],
        ignore_index=True,
    ).to_csv(sub_csv, index=False)

    with SessionTesting() as db:
        ingest_csv_to_database(db, csv_path=sub_csv, config_dir=Path("config"))

    sample_ids = (
        pd.read_csv(sub_csv)["customerID"].astype(str).head(3).tolist()
    )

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

    try:
        with TestClient(app) as client:
            yield client, sample_ids
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_segmentation_auth_and_empty_state(seg_api_client: tuple[TestClient, list[str]]) -> None:
    """Segmentation endpoints require API key auth and return 404 before first run."""
    client, customer_ids = seg_api_client
    headers = {"X-API-Key": "test-api-key"}

    assert client.get("/api/v1/segments").status_code == 401
    assert client.post("/api/v1/segments/run", json={"k": None}).status_code == 401
    assert client.get(f"/api/v1/segments/customer/{customer_ids[0]}").status_code == 401

    empty_resp = client.get("/api/v1/segments", headers=headers)
    assert empty_resp.status_code == 200
    assert empty_resp.json()["run_id"] is None
    assert empty_resp.json()["clusters"] == []
    assert client.get("/api/v1/segments/clusters", headers=headers).status_code == 404
    assert client.get(f"/api/v1/segments/customer/{customer_ids[0]}", headers=headers).status_code == 404

    # Invalid k bounds rejected by schema validation
    assert client.post("/api/v1/segments/run", headers=headers, json={"k": 1}).status_code == 422
    assert client.post("/api/v1/segments/run", headers=headers, json={"k": 9}).status_code == 422


def test_segmentation_run_lookup_filter_and_rename(
    seg_api_client: tuple[TestClient, list[str]],
) -> None:
    """Running K-Means persists clusters, supports filtering, customer lookup, and renaming."""
    client, customer_ids = seg_api_client
    headers = {"X-API-Key": "test-api-key"}

    run_resp = client.post("/api/v1/segments/run", headers=headers, json={"k": 3})
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["k"] == 3
    assert body["total_customers"] == 150
    assert body["filtered_customers"] == 150
    assert len(body["clusters"]) == 3
    assert len(body["k_evaluation"]) == 7  # k=2..8
    assert len(body["pca_points"]) == 150
    assert sum(c["customer_count"] for c in body["clusters"]) == 150
    for forbidden in ("customerID", "Churn", "gender", "SeniorCitizen"):
        assert forbidden not in body["features"]

    # Filter by cluster_no=0 narrows filtered_customers cleanly
    filtered_resp = client.get("/api/v1/segments?cluster_no=0", headers=headers)
    assert filtered_resp.status_code == 200
    filtered = filtered_resp.json()
    expected_c0 = next(c["customer_count"] for c in body["clusters"] if c["cluster_no"] == 0)
    assert filtered["filtered_customers"] == expected_c0
    assert all(pt["cluster_no"] == 0 for pt in filtered["pca_points"])

    # Cluster profiles endpoint
    clusters_resp = client.get("/api/v1/segments/clusters", headers=headers)
    assert clusters_resp.status_code == 200
    assert len(clusters_resp.json()["clusters"]) == 3

    # Individual customer lookup + 404 on missing ID
    cid = customer_ids[0]
    lookup_resp = client.get(f"/api/v1/segments/customer/{cid}", headers=headers)
    assert lookup_resp.status_code == 200
    lookup = lookup_resp.json()
    assert lookup["customer_id"] == cid
    assert lookup["cluster_no"] in {0, 1, 2}
    assert lookup["cluster_profile"]["customer_count"] > 0

    assert client.get("/api/v1/segments/customer/MISSING-000", headers=headers).status_code == 404

    # Rename cluster persists in DB
    target_cluster_id = body["clusters"][0]["id"]
    patch_resp = client.patch(
        f"/api/v1/segments/clusters/{target_cluster_id}",
        headers=headers,
        json={"name": "Short-Tenure Fiber"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["name"] == "Short-Tenure Fiber"

    refreshed = client.get("/api/v1/segments/clusters", headers=headers).json()
    assert any(c["name"] == "Short-Tenure Fiber" for c in refreshed["clusters"])
