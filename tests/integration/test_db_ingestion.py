from pathlib import Path

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from backend.app.db.base import Base
from backend.app.db.models import Customer, RetentionRule
from backend.app.services.dataset_service import (
    get_dataset_stats_payload,
    ingest_csv_to_database,
)

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def test_idempotent_ingestion_and_real_db_stats(tmp_path: Path) -> None:
    """Ingesting the real CSV stores all 7,043 rows and re-running creates zero duplicates."""
    db_path = tmp_path / "integration_phase1.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    SessionTesting = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    try:
        with SessionTesting() as db:  # type: Session
            first = ingest_csv_to_database(db, csv_path=REAL_CSV_PATH, config_dir=Path("config"))
            assert first["total_rows"] == 7043
            assert first["valid_rows"] == 7043
            assert first["inserted_rows"] == 7043
            assert first["updated_rows"] == 0
            assert first["rejected_rows"] == 0

            # Re-run ingestion: must update existing rows and create zero duplicates
            second = ingest_csv_to_database(db, csv_path=REAL_CSV_PATH, config_dir=Path("config"))
            assert second["inserted_rows"] == 0
            assert second["updated_rows"] == 7043

            db_count = db.scalar(select(func.count()).select_from(Customer))
            assert db_count == 7043

            rule_count = db.scalar(select(func.count()).select_from(RetentionRule))
            assert rule_count == 7

            stats = get_dataset_stats_payload(db)
            assert stats["total_customers"] == 7043
            assert stats["churned_customers"] == 1869
            assert stats["non_churned_customers"] == 5174
            assert stats["churn_percentage"] == 26.54
            assert stats["avg_monthly_charges"] == 64.76
            assert len(stats["churn_by_contract"]) == 3
            assert len(stats["churn_by_tenure_band"]) == 4
    finally:
        engine.dispose()
