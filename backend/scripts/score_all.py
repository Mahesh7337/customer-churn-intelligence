from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings  # noqa: E402
from backend.app.db.session import SessionLocal  # noqa: E402
from backend.app.repositories import (  # noqa: E402
    customer_repository,
    model_repository,
    prediction_repository,
)
from backend.app.services.prediction_service import (  # noqa: E402
    _customer_orm_to_input_dict,
    _get_risk_cutoffs,
)
from ml.predict import assign_risk_band  # noqa: E402


def score_baseline_from_artifacts() -> dict[str, int | str]:
    """Store honest baseline probabilities (OOF for train, held-out for test) for all customers."""
    settings = get_settings()
    with SessionLocal() as db:
        active = model_repository.get_active_model(db)
        if active is None:
            raise SystemExit("No active model version found. Run `python -m ml.train` first.")

        artifact_dir = Path(active.artifact_path).parent
        oof_path = artifact_dir / "oof_predictions.parquet"
        test_path = artifact_dir / "test_predictions.parquet"
        if not oof_path.is_file() or not test_path.is_file():
            raise SystemExit(f"Baseline parquet files missing in {artifact_dir}")

        oof_df = pd.read_parquet(oof_path)
        test_df = pd.read_parquet(test_path)
        combined = pd.concat([oof_df, test_df], ignore_index=True)

        medium_cutoff, high_cutoff = _get_risk_cutoffs(db, settings.config_dir)
        threshold = float(active.threshold)

        all_customers = customer_repository.fetch_all_customers_df(db)
        input_by_id: dict[str, dict] = {}
        for _, row in all_customers.iterrows():
            cid = str(row["customer_id"])
            input_by_id[cid] = {
                k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()
            }

        items: list[dict] = []
        for _, row in combined.iterrows():
            cid = str(row["customer_id"])
            prob = round(float(row["probability"]), 5)
            cust_input = input_by_id.get(cid)
            if cust_input is None:
                cust_obj = customer_repository.get_customer_by_id(db, cid)
                if cust_obj is None:
                    continue
                cust_input = _customer_orm_to_input_dict(cust_obj)

            items.append(
                {
                    "customer_id": cid,
                    "input": cust_input,
                    "probability": prob,
                    "threshold": threshold,
                    "predicted_churn": bool(prob >= threshold),
                    "risk_band": assign_risk_band(
                        prob, medium_cutoff=medium_cutoff, high_cutoff=high_cutoff
                    ),
                }
            )

        active_version = active.version
        inserted = prediction_repository.bulk_insert_baseline_predictions(
            db, model_version_id=active.id, items=items
        )

    return {
        "model_version": active_version,
        "baseline_predictions_stored": inserted,
    }


if __name__ == "__main__":
    result = score_baseline_from_artifacts()
    print(json.dumps(result, indent=2))
