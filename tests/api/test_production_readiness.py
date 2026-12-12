from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.main import create_app
from tests.api.test_history_and_monitoring_endpoints import _build_client

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_production_settings_enforce_distinct_strong_secrets_and_strict_cors() -> None:
    """Production mode rejects placeholder/short secrets, duplicate keys, and wildcard CORS."""
    base_kwargs = {
        "_env_file": None,
        "DATABASE_URL": "postgresql+psycopg://app:StrongProdPass!99@db:5432/churn_platform",
        "ENVIRONMENT": "Production",
        "CORS_ORIGINS": "https://churn.example.com",
    }

    with pytest.raises(ValidationError, match="non-placeholder"):
        Settings(**base_kwargs, API_KEY="dev-frontend-api-key-change-me", ADMIN_API_KEY="A" * 32)

    with pytest.raises(ValidationError, match="distinct"):
        same = "S" * 32
        Settings(**base_kwargs, API_KEY=same, ADMIN_API_KEY=same)

    with pytest.raises(ValidationError, match="Wildcard"):
        Settings(
            _env_file=None,
            DATABASE_URL=base_kwargs["DATABASE_URL"],
            ENVIRONMENT="Production",
            API_KEY="FrontEndProdKey_123456",
            ADMIN_API_KEY="AdminProdKey_78901234",
            CORS_ORIGINS="*",
        )

    valid_prod = Settings(
        **base_kwargs,
        API_KEY="FrontEndProdKey_123456",
        ADMIN_API_KEY="AdminProdKey_78901234",
    )
    assert valid_prod.is_production is True
    assert valid_prod.docs_enabled is False


def test_security_headers_docs_toggle_and_payload_limit() -> None:
    """API responses include hardening headers, hide /docs in Production, and reject huge bodies."""
    prod_settings = Settings(
        _env_file=None,
        DATABASE_URL="sqlite:///:memory:",
        ENVIRONMENT="Production",
        API_KEY="FrontEndProdKey_123456",
        ADMIN_API_KEY="AdminProdKey_78901234",
        CORS_ORIGINS="https://churn.example.com",
        MAX_REQUEST_BODY_BYTES=1024,
    )
    app = create_app(settings=prod_settings)
    with TestClient(app) as client:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["x-frame-options"] == "DENY"
        assert resp.headers["cache-control"] == "no-store"
        assert "x-request-id" in resp.headers

        # Swagger UI is disabled by default in Production
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        oversized = client.post(
            "/api/v1/predictions",
            headers={"X-API-Key": prod_settings.api_key, "Content-Length": "4096"},
            json={"customer_id": "7590-VHVEG"},
        )
        assert oversized.status_code == 413
        assert oversized.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_corrupted_model_artifact_and_invalid_csv_uploads_handled_safely(
    tmp_path: Path,
) -> None:
    """Corrupted pipeline artifacts return 503 cleanly; empty/binary CSV uploads return 400."""
    client, engine, _ = _build_client(tmp_path, with_data_and_model=True)
    headers = {"X-API-Key": "test-api-key"}
    admin_headers = {"X-API-Key": "test-admin-key"}
    try:
        with client:
            # Corrupt the active saved pipeline artifact on disk
            from backend.app.services import prediction_service

            prediction_service._PIPELINE_CACHE.clear()
            for joblib_path in (tmp_path / "artifacts").rglob("pipeline.joblib"):
                joblib_path.write_bytes(b"corrupted-model-bytes")

            bad_pred = client.post(
                "/api/v1/predictions",
                headers=headers,
                json={"customer_id": "7590-VHVEG"},
            )
            assert bad_pred.status_code == 503
            assert "failed integrity verification" in bad_pred.json()["error"]["message"]

            # Empty and non-UTF-8 batch/ingest uploads fail with 400 cleanly
            empty_batch = client.post(
                "/api/v1/predictions/batch",
                headers=headers,
                files={"file": ("empty.csv", b"", "text/csv")},
            )
            assert empty_batch.status_code == 400

            bad_encoding = client.post(
                "/api/v1/datasets/ingest",
                headers=admin_headers,
                files={"file": ("bad.csv", b"\xff\xfe\x00\x00", "text/csv")},
            )
            assert bad_encoding.status_code == 400
    finally:
        from backend.app.services import prediction_service

        prediction_service._PIPELINE_CACHE.clear()
        client.app.dependency_overrides.clear()
        engine.dispose()


def test_docker_and_env_example_production_setup() -> None:
    """Validate Dockerfiles, Compose topology, .dockerignore, and secret-free .env.example."""
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"db", "api", "frontend"} <= set(services.keys())
    assert services["db"]["volumes"] == ["pgdata:/var/lib/postgresql/data"]
    assert "healthcheck" in services["db"]
    assert "healthcheck" in services["api"]
    assert "healthcheck" in services["frontend"]
    assert services["frontend"]["environment"]["API_BASE_URL"] == "http://api:8000/api/v1"
    assert "pgdata" in compose["volumes"]

    backend_df = (PROJECT_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    frontend_df = (PROJECT_ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in backend_df
    assert "USER appuser" in frontend_df
    assert "libgomp1" in backend_df
    assert "alembic -c backend/alembic.ini upgrade head" in backend_df

    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".env" in dockerignore
    assert "*.db" in dockerignore

    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "replace_with_" in env_example
    assert "test-api-key" not in env_example


def test_postgres_url_normalization_and_external_db_guard() -> None:
    """Standard postgres:// and postgresql:// URIs normalize to psycopg3 and respect REQUIRE_EXTERNAL_DB."""
    s1 = Settings(
        _env_file=None,
        DATABASE_URL="postgres://user:StrongPass123!@db.example.com:5432/churn",
        API_KEY="FrontEndProdKey_123456",
        ADMIN_API_KEY="AdminProdKey_78901234",
        REQUIRE_EXTERNAL_DB=True,
    )
    assert s1.database_url.startswith("postgresql+psycopg://")

    s2 = Settings(
        _env_file=None,
        DATABASE_URL="postgresql://user:StrongPass123!@db.example.com:5432/churn?sslmode=require",
        API_KEY="FrontEndProdKey_123456",
        ADMIN_API_KEY="AdminProdKey_78901234",
        REQUIRE_EXTERNAL_DB=True,
    )
    assert s2.database_url.startswith("postgresql+psycopg://")

    with pytest.raises(ValidationError, match="REQUIRE_EXTERNAL_DB"):
        Settings(
            _env_file=None,
            DATABASE_URL="sqlite:///./churn_dev.db",
            API_KEY="FrontEndProdKey_123456",
            ADMIN_API_KEY="AdminProdKey_78901234",
            REQUIRE_EXTERNAL_DB=True,
        )


def test_bootstrap_database_idempotent_with_saved_artifacts(tmp_path: Path) -> None:
    """bootstrap_database seeds an empty DB from CSV/artifacts cleanly and skips on rerun."""
    import pandas as pd
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.db.base import Base
    from backend.scripts.bootstrap import bootstrap_database
    from ml.data import load_and_validate_csv
    from ml.train import train_and_compare_models

    real_csv = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    raw_df = pd.read_csv(real_csv)
    sample_csv = tmp_path / "sample.csv"
    pd.concat(
        [raw_df[raw_df["Churn"] == "Yes"].head(20), raw_df[raw_df["Churn"] == "No"].head(20)],
        ignore_index=True,
    ).to_csv(sample_csv, index=False)

    artifact_dir = tmp_path / "artifacts"
    ingested = load_and_validate_csv(sample_csv)
    train_and_compare_models(
        df=pd.DataFrame(ingested.records),
        artifact_root=artifact_dir,
        dataset_sha256=ingested.sha256,
        version_prefix="v_boot_test",
        n_iter_override=1,
        cv_folds_override=2,
        model_keys=["logistic_regression"],
    )

    db_file = tmp_path / "boot.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    try:
        settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            API_KEY="test-api-key",
            ADMIN_API_KEY="test-admin-key",
            MODEL_DIR=artifact_dir,
            CONFIG_DIR=PROJECT_ROOT / "config",
            DATA_PATH=sample_csv,
        )
        with SessionTesting() as db:
            first_run = bootstrap_database(db, settings)
            assert first_run["ingested_customers"] == 40
            assert first_run["registered_models"] == 1
            assert first_run["baseline_predictions"] == 40
            assert first_run["segmentation_initialized"] is True

            second_run = bootstrap_database(db, settings)
            assert second_run["ingested_customers"] == 0
            assert second_run["registered_models"] == 0
            assert second_run["baseline_predictions"] == 0
            assert second_run["segmentation_initialized"] is False
            assert second_run["recommendations_created"] == 0
    finally:
        engine.dispose()


def test_huggingface_spaces_deployment_files_and_exclusions() -> None:
    """Validate HF Dockerfile, Nginx WebSocket proxy, LF entrypoint, README metadata, and Git files."""
    root_df = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE 7860" in root_df
    assert "USER 1000" in root_df
    assert "nginx" in root_df
    assert "libgomp1" in root_df
    assert "API_BASE_URL=http://127.0.0.1:8000/api/v1" in root_df
    assert "REQUIRE_EXTERNAL_DB=true" in root_df
    assert "COPY data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv" in root_df

    nginx_conf = (PROJECT_ROOT / "deploy" / "nginx" / "nginx.conf").read_text(encoding="utf-8")
    assert "listen 7860 default_server;" in nginx_conf
    assert "location /api/" in nginx_conf
    assert "location /_stcore/stream" in nginx_conf
    assert "Upgrade $http_upgrade;" in nginx_conf
    assert "Connection $connection_upgrade;" in nginx_conf
    assert "pid /tmp/nginx/nginx.pid;" in nginx_conf

    start_bytes = (PROJECT_ROOT / "deploy" / "start-hf.sh").read_bytes()
    assert b"\r\n" not in start_bytes
    start_sh = start_bytes.decode("utf-8")
    assert "alembic -c backend/alembic.ini upgrade head" in start_sh
    assert "python -m backend.scripts.bootstrap" in start_sh
    assert "uvicorn backend.app.main:app" in start_sh
    assert "streamlit run frontend/app.py" in start_sh
    assert "--server.port=8501" in start_sh

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---\n")
    frontmatter = yaml.safe_load(readme_text.split("---", 2)[1])
    assert frontmatter["sdk"] == "docker"
    assert frontmatter["app_port"] == 7860

    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", ".venv/", "*.db", "*.sqlite*", "data/private/", "data/uploads/"):
        assert pattern in gitignore
    assert "!data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv" in gitignore

    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "/WA_Fn-UseC_-Telco-Customer-Churn.csv" in dockerignore

    gitattributes = (PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.joblib filter=lfs" in gitattributes

