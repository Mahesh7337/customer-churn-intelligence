from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings  # noqa: E402
from backend.app.db.base import Base  # noqa: E402
from backend.app.db.session import SessionLocal, engine  # noqa: E402
from backend.app.services.dataset_service import ingest_csv_to_database  # noqa: E402


def main() -> int:
    """CLI entrypoint to validate and ingest the Telco CSV dataset into the database."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest Telco Customer Churn CSV into DB.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=settings.data_path,
        help="Path to the Telco Customer Churn CSV file.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=settings.config_dir,
        help="Path to YAML configuration directory.",
    )
    args = parser.parse_args()

    # Ensure tables exist when running locally outside Alembic if needed
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        summary = ingest_csv_to_database(db, csv_path=args.csv, config_dir=args.config_dir)

    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
