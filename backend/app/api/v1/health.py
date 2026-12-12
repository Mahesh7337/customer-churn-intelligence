from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import inspect, text
from sqlalchemy.exc import SQLAlchemyError

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import require_api_key
from backend.app.db.session import create_db_engine
from backend.app.db.session import engine as session_engine
from backend.app.schemas.health import HealthResponse

router = APIRouter()


def check_dataset_and_db(database_url: str) -> tuple[str, str, bool, str | None]:
    """Check database connectivity, dialect, dataset status, and active model version."""
    use_session_engine = (
        session_engine.url.render_as_string(hide_password=False) == database_url
    )
    target_engine = session_engine if use_session_engine else create_db_engine(database_url)
    try:
        with target_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            inspector = inspect(conn)
            has_customers = inspector.has_table("customers")
            dataset_loaded = (
                conn.execute(text("SELECT 1 FROM customers LIMIT 1")).first() is not None
                if has_customers
                else False
            )
            active_model_version: str | None = None
            if inspector.has_table("model_versions"):
                row = conn.execute(
                    text("SELECT version FROM model_versions WHERE is_active LIMIT 1")
                ).first()
                if row is not None:
                    active_model_version = str(row[0])
        return "connected", target_engine.dialect.name, dataset_loaded, active_model_version
    except SQLAlchemyError:
        return "unreachable", target_engine.dialect.name, False, None
    finally:
        if not use_session_engine:
            target_engine.dispose()


@router.get("/health", response_model=HealthResponse)
def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Report API, database, dataset, and active model status without fabricated values."""
    db_status, db_dialect, dataset_loaded, active_version = check_dataset_and_db(
        settings.database_url
    )
    overall = "ok" if db_status == "connected" else "degraded"
    return HealthResponse(
        status=overall,
        api="ok",
        database=db_status,
        database_dialect=db_dialect,
        model="ready" if active_version else "none",
        model_version=active_version,
        dataset_loaded=dataset_loaded,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/auth/verify", dependencies=[Depends(require_api_key)])
def verify_api_key() -> dict[str, bool]:
    """Verify that the caller supplied a valid X-API-Key header."""
    return {"authenticated": True}
