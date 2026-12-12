from pathlib import Path

import pandas as pd
import pytest

from ml.data import DatasetValidationError, load_and_validate_csv

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _write_csv(tmp_path: Path, rows: list[dict[str, object]], name: str = "sample.csv") -> Path:
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _valid_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "customerID": "CUST-0001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 55.25,
        "TotalCharges": "663.00",
        "Churn": "No",
    }
    base.update(overrides)
    return base


def test_real_telco_csv_validation_and_statistics() -> None:
    """Real Telco CSV loads all 7,043 rows with numeric TotalCharges and exact pandas stats."""
    result = load_and_validate_csv(REAL_CSV_PATH)
    raw_df = pd.read_csv(REAL_CSV_PATH)

    assert result.total_rows == len(raw_df) == 7043
    assert result.valid_rows == 7043
    assert result.rejected_rows == 0
    assert len(result.sha256) == 64

    # Tenure == 0 rows with blank TotalCharges are coerced to 0.0 numeric
    tenure_zero_rows = [r for r in result.records if r["tenure"] == 0]
    assert len(tenure_zero_rows) == 11
    assert all(r["total_charges"] == 0.0 for r in tenure_zero_rows)

    expected_churned = int((raw_df["Churn"] == "Yes").sum())
    expected_non_churned = int((raw_df["Churn"] == "No").sum())
    expected_pct = round((expected_churned / len(raw_df)) * 100.0, 2)
    expected_avg_mc = round(float(raw_df["MonthlyCharges"].mean()), 2)

    assert result.statistics["total_customers"] == 7043
    assert result.statistics["churned_customers"] == expected_churned
    assert result.statistics["non_churned_customers"] == expected_non_churned
    assert result.statistics["churn_percentage"] == expected_pct
    assert result.statistics["avg_monthly_charges"] == expected_avg_mc


def test_missing_required_columns_raises_validation_error(tmp_path: Path) -> None:
    """CSV missing required columns fails fast listing missing column names."""
    bad_csv = tmp_path / "missing_cols.csv"
    pd.DataFrame([{"customerID": "1234", "tenure": 5}]).to_csv(bad_csv, index=False)

    with pytest.raises(DatasetValidationError) as exc_info:
        load_and_validate_csv(bad_csv)
    assert "Contract" in exc_info.value.missing_columns
    assert "TotalCharges" in exc_info.value.missing_columns


def test_duplicate_customer_id_and_invalid_rows_rejected(tmp_path: Path) -> None:
    """Duplicate customerID, invalid TotalCharges, and contradictory services are rejected."""
    rows = [
        _valid_row(customerID="A-1", tenure=0, TotalCharges="   "),
        _valid_row(customerID="A-1"),  # duplicate
        _valid_row(customerID="A-2", TotalCharges="not-a-number"),
        _valid_row(customerID="A-3", PhoneService="No", MultipleLines="Yes"),
        _valid_row(customerID="A-4", InternetService="No", OnlineSecurity="Yes"),
        _valid_row(customerID=""),  # missing customerID
    ]
    csv_path = _write_csv(tmp_path, rows)
    result = load_and_validate_csv(csv_path)

    assert result.total_rows == 6
    assert result.valid_rows == 1
    assert result.rejected_rows == 5
    assert result.records[0]["customer_id"] == "A-1"
    assert result.records[0]["total_charges"] == 0.0
    reasons = " | ".join(err.reason for err in result.errors)
    assert "Duplicate customerID" in reasons
    assert "Invalid TotalCharges" in reasons
    assert "MultipleLines" in reasons
    assert "OnlineSecurity" in reasons
    assert "Missing customerID" in reasons


def test_invalid_churn_label_and_nonzero_tenure_blank_total_charges(tmp_path: Path) -> None:
    """Invalid Churn labels are rejected and blank TotalCharges for tenure > 0 stays None."""
    rows = [
        _valid_row(customerID="B-1", tenure=5, TotalCharges=" ", Churn="Yes"),
        _valid_row(customerID="B-2", Churn="Maybe"),
        _valid_row(customerID="B-3", Churn=""),
    ]
    csv_path = _write_csv(tmp_path, rows)
    result = load_and_validate_csv(csv_path, require_target=True)

    assert result.total_rows == 3
    assert result.valid_rows == 1
    assert result.rejected_rows == 2
    assert result.records[0]["customer_id"] == "B-1"
    assert result.records[0]["total_charges"] is None
    assert result.records[0]["churn"] is True
    reasons = " | ".join(err.reason for err in result.errors)
    assert "Invalid Churn value 'Maybe'" in reasons
    assert "Missing target column Churn" in reasons
