from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

DEFAULT_FEATURES_CONFIG_PATH = Path("config/features.yaml")


class DatasetValidationError(Exception):
    """Raised when the CSV file is missing, unreadable, or lacks required columns."""

    def __init__(self, message: str, missing_columns: list[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.missing_columns = missing_columns or []


@dataclass
class RowValidationError:
    """Represents a single rejected CSV row and the reason it failed validation."""

    row_number: int
    customer_id: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_number": self.row_number,
            "customer_id": self.customer_id,
            "reason": self.reason,
        }


@dataclass
class IngestionResult:
    """Validated customer records alongside row-level diagnostics and summary statistics."""

    records: list[dict[str, Any]]
    total_rows: int
    valid_rows: int
    rejected_rows: int
    errors: list[RowValidationError] = field(default_factory=list)
    sha256: str = ""
    statistics: dict[str, Any] = field(default_factory=dict)


def load_features_config(config_path: Path = DEFAULT_FEATURES_CONFIG_PATH) -> dict[str, Any]:
    """Load column definitions and allowed categorical values from YAML."""
    if not config_path.is_file():
        raise DatasetValidationError(f"Features configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise DatasetValidationError("Invalid features configuration format.")
    return data


def compute_file_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_senior_citizen(raw_value: Any) -> bool | None:
    """Parse SeniorCitizen values (0/1 or boolean strings) into a Python bool."""
    if pd.isna(raw_value):
        return None
    if isinstance(raw_value, bool):
        return raw_value
    text = str(raw_value).strip().lower()
    if text in {"1", "1.0", "true", "yes"}:
        return True
    if text in {"0", "0.0", "false", "no"}:
        return False
    return None


def _parse_int_non_negative(raw_value: Any) -> int | None:
    """Parse an integer >= 0; return None if invalid."""
    if pd.isna(raw_value):
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except ValueError:
        return None
    if not numeric.is_integer() or numeric < 0:
        return None
    return int(numeric)


def _parse_float_non_negative(raw_value: Any) -> tuple[float | None, bool]:
    """Parse a float >= 0.

    Returns (value, is_valid_format). Blank values return (None, True).
    Non-numeric or negative values return (None, False).
    """
    if pd.isna(raw_value):
        return None, True
    text = str(raw_value).strip()
    if not text:
        return None, True
    try:
        numeric = float(text)
    except ValueError:
        return None, False
    if pd.isna(numeric) or numeric < 0:
        return None, False
    return round(numeric, 2), True


def compute_dataset_statistics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute actual summary statistics from validated customer records."""
    total_customers = len(records)
    if total_customers == 0:
        return {
            "total_customers": 0,
            "churned_customers": 0,
            "non_churned_customers": 0,
            "unlabeled_customers": 0,
            "churn_percentage": None,
            "avg_monthly_charges": None,
            "avg_total_charges": None,
            "avg_tenure": None,
        }

    churned = sum(1 for row in records if row.get("churn") is True)
    non_churned = sum(1 for row in records if row.get("churn") is False)
    unlabeled = total_customers - churned - non_churned
    labeled = churned + non_churned
    churn_pct = round((churned / labeled) * 100.0, 2) if labeled > 0 else None

    monthly_values = [float(row["monthly_charges"]) for row in records]
    total_values = [
        float(row["total_charges"]) for row in records if row.get("total_charges") is not None
    ]
    tenure_values = [int(row["tenure"]) for row in records]

    return {
        "total_customers": total_customers,
        "churned_customers": churned,
        "non_churned_customers": non_churned,
        "unlabeled_customers": unlabeled,
        "churn_percentage": churn_pct,
        "avg_monthly_charges": round(sum(monthly_values) / len(monthly_values), 2),
        "avg_total_charges": (
            round(sum(total_values) / len(total_values), 2) if total_values else None
        ),
        "avg_tenure": round(sum(tenure_values) / len(tenure_values), 2),
    }


def _validate_service_consistency(row_dict: dict[str, str], addon_columns: list[str]) -> str | None:
    """Verify phone and internet add-on fields do not contradict base service flags."""
    if row_dict["PhoneService"] == "No" and row_dict["MultipleLines"] != "No phone service":
        return "PhoneService is 'No' so MultipleLines must be 'No phone service'."

    if row_dict["PhoneService"] == "Yes" and row_dict["MultipleLines"] == "No phone service":
        return "PhoneService is 'Yes' so MultipleLines cannot be 'No phone service'."

    internet_service = row_dict["InternetService"]
    if internet_service == "No":
        invalid_addons = [
            col for col in addon_columns if row_dict[col] != "No internet service"
        ]
        if invalid_addons:
            return (
                "InternetService is 'No' so add-on columns must be 'No internet service': "
                + ", ".join(invalid_addons)
            )
    else:
        invalid_addons = [
            col for col in addon_columns if row_dict[col] == "No internet service"
        ]
        if invalid_addons:
            return (
                "InternetService is active so add-on columns cannot be 'No internet service': "
                + ", ".join(invalid_addons)
            )
    return None


def load_and_validate_csv(
    csv_path: Path,
    features_config: dict[str, Any] | None = None,
    require_target: bool = True,
    for_scoring: bool = False,
) -> IngestionResult:
    """Load, validate, and clean the Telco Customer Churn CSV into typed customer records."""
    if not csv_path.is_file():
        raise DatasetValidationError(f"Dataset file not found: {csv_path}")

    config = features_config or load_features_config()
    id_col = str(config.get("id_column", "customerID"))
    target_col = str(config.get("target_column", "Churn"))
    addon_columns = list(
        config.get(
            "addon_columns",
            [
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
            ],
        )
    )
    allowed_values: dict[str, list[Any]] = dict(config.get("allowed_values", {}))

    required_categorical = [
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        *addon_columns,
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]
    if not for_scoring:
        required_categorical = ["gender", *required_categorical]

    required_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        *required_categorical,
    ]
    if not for_scoring:
        required_columns = [id_col, "SeniorCitizen", *required_columns]
    if require_target and not for_scoring:
        required_columns.append(target_col)

    try:
        raw_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(f"CSV file must be UTF-8 encoded: {exc}") from exc
    except Exception as exc:
        raise DatasetValidationError(f"Failed to read CSV file: {exc}") from exc

    if raw_df.empty and len(raw_df.columns) == 0:
        raise DatasetValidationError("CSV file is empty.")

    raw_df.columns = [str(col).strip() for col in raw_df.columns]
    missing_cols = [col for col in required_columns if col not in raw_df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Missing required columns: {', '.join(missing_cols)}",
            missing_columns=missing_cols,
        )

    sha256 = compute_file_sha256(csv_path)
    seen_ids: set[str] = set()
    valid_records: list[dict[str, Any]] = []
    errors: list[RowValidationError] = []

    for idx, row in raw_df.iterrows():
        csv_row_num = int(idx) + 2  # 1-based header + 1-based data row
        raw_id = str(row.get(id_col, "")).strip()

        if not raw_id:
            if not for_scoring:
                errors.append(
                    RowValidationError(csv_row_num, None, f"Missing {id_col}.")
                )
                continue
            raw_id = ""
        elif len(raw_id) > 20:
            errors.append(
                RowValidationError(csv_row_num, raw_id, f"{id_col} exceeds 20 characters.")
            )
            continue
        elif raw_id in seen_ids:
            errors.append(
                RowValidationError(csv_row_num, raw_id, f"Duplicate {id_col}: {raw_id}.")
            )
            continue

        senior_citizen: bool | None
        if for_scoring and "SeniorCitizen" not in raw_df.columns:
            senior_citizen = False
        else:
            senior_citizen = _parse_senior_citizen(row.get("SeniorCitizen"))
            if senior_citizen is None:
                errors.append(
                    RowValidationError(csv_row_num, raw_id or None, "Invalid SeniorCitizen value.")
                )
                continue

        tenure = _parse_int_non_negative(row.get("tenure"))
        if tenure is None:
            errors.append(
                RowValidationError(csv_row_num, raw_id, "Invalid tenure; expected integer >= 0.")
            )
            continue

        monthly_charges, monthly_valid = _parse_float_non_negative(row.get("MonthlyCharges"))
        if not monthly_valid or monthly_charges is None:
            errors.append(
                RowValidationError(
                    csv_row_num, raw_id, "Invalid MonthlyCharges; expected numeric >= 0."
                )
            )
            continue

        total_charges, total_valid = _parse_float_non_negative(row.get("TotalCharges"))
        if not total_valid:
            errors.append(
                RowValidationError(
                    csv_row_num, raw_id, "Invalid TotalCharges; expected numeric >= 0 or blank."
                )
            )
            continue
        if total_charges is None and tenure == 0:
            total_charges = 0.0

        cat_values: dict[str, str] = {}
        cat_error: str | None = None
        for col in required_categorical:
            val = str(row.get(col, "")).strip()
            allowed = [str(item) for item in allowed_values.get(col, [])]
            if not val:
                cat_error = f"Missing value for {col}."
                break
            if allowed and val not in allowed:
                cat_error = f"Invalid value '{val}' for {col}."
                break
            cat_values[col] = val

        if cat_error:
            errors.append(RowValidationError(csv_row_num, raw_id, cat_error))
            continue

        consistency_error = _validate_service_consistency(cat_values, addon_columns)
        if consistency_error:
            errors.append(RowValidationError(csv_row_num, raw_id, consistency_error))
            continue

        churn_bool: bool | None = None
        if target_col in raw_df.columns:
            raw_churn = str(row.get(target_col, "")).strip()
            if not raw_churn:
                if require_target:
                    errors.append(
                        RowValidationError(csv_row_num, raw_id, f"Missing target column {target_col}.")
                    )
                    continue
            elif raw_churn == "Yes":
                churn_bool = True
            elif raw_churn == "No":
                churn_bool = False
            else:
                errors.append(
                    RowValidationError(
                        csv_row_num, raw_id, f"Invalid {target_col} value '{raw_churn}'."
                    )
                )
                continue

        if raw_id:
            seen_ids.add(raw_id)
        valid_records.append(
            {
                "customer_id": raw_id or None,
                "gender": cat_values.get("gender", "Female"),
                "senior_citizen": senior_citizen,
                "partner": cat_values["Partner"],
                "dependents": cat_values["Dependents"],
                "tenure": tenure,
                "phone_service": cat_values["PhoneService"],
                "multiple_lines": cat_values["MultipleLines"],
                "internet_service": cat_values["InternetService"],
                "online_security": cat_values["OnlineSecurity"],
                "online_backup": cat_values["OnlineBackup"],
                "device_protection": cat_values["DeviceProtection"],
                "tech_support": cat_values["TechSupport"],
                "streaming_tv": cat_values["StreamingTV"],
                "streaming_movies": cat_values["StreamingMovies"],
                "contract": cat_values["Contract"],
                "paperless_billing": cat_values["PaperlessBilling"],
                "payment_method": cat_values["PaymentMethod"],
                "monthly_charges": monthly_charges,
                "total_charges": total_charges,
                "churn": churn_bool,
            }
        )

    total_rows = int(len(raw_df))
    return IngestionResult(
        records=valid_records,
        total_rows=total_rows,
        valid_rows=len(valid_records),
        rejected_rows=len(errors),
        errors=errors,
        sha256=sha256,
        statistics=compute_dataset_statistics(valid_records),
    )
