from pathlib import Path

import numpy as np
import pandas as pd

from ml.data import load_and_validate_csv
from ml.eda import compute_eda_report
from ml.features import TelcoFeatureEngineer
from ml.preprocess import (
    build_preprocessing_pipeline,
    get_transformed_feature_names,
    split_features_target_and_ids,
)

REAL_CSV_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customer_id": "CUST-01",
                "gender": "Female",
                "senior_citizen": False,
                "partner": "Yes",
                "dependents": "No",
                "tenure": 0,
                "phone_service": "Yes",
                "multiple_lines": "No",
                "internet_service": "DSL",
                "online_security": "Yes",
                "online_backup": "Yes",
                "device_protection": "No",
                "tech_support": "No",
                "streaming_tv": "No",
                "streaming_movies": "No",
                "contract": "Month-to-month",
                "paperless_billing": "Yes",
                "payment_method": "Electronic check",
                "monthly_charges": 60.0,
                "total_charges": 0.0,
                "churn": True,
            },
            {
                "customer_id": "CUST-02",
                "gender": "Male",
                "senior_citizen": True,
                "partner": "No",
                "dependents": "No",
                "tenure": 20,
                "phone_service": "No",
                "multiple_lines": "No phone service",
                "internet_service": "Fiber optic",
                "online_security": "No",
                "online_backup": "No",
                "device_protection": "Yes",
                "tech_support": "Yes",
                "streaming_tv": "Yes",
                "streaming_movies": "No",
                "contract": "One year",
                "paperless_billing": "No",
                "payment_method": "Bank transfer (automatic)",
                "monthly_charges": 90.0,
                "total_charges": 1800.0,
                "churn": False,
            },
            {
                "customer_id": "CUST-03",
                "gender": "Female",
                "senior_citizen": False,
                "partner": "No",
                "dependents": "Yes",
                "tenure": 60,
                "phone_service": "Yes",
                "multiple_lines": "Yes",
                "internet_service": "No",
                "online_security": "No internet service",
                "online_backup": "No internet service",
                "device_protection": "No internet service",
                "tech_support": "No internet service",
                "streaming_tv": "No internet service",
                "streaming_movies": "No internet service",
                "contract": "Two year",
                "paperless_billing": "No",
                "payment_method": "Credit card (automatic)",
                "monthly_charges": 25.0,
                "total_charges": 1500.0,
                "churn": False,
            },
        ]
    )


def test_feature_engineering_calculations_and_edge_cases() -> None:
    """Engineered features compute accurately including tenure == 0 safe spend fallback."""
    df = _sample_df()
    X, y, customer_ids, group_df = split_features_target_and_ids(df)

    assert customer_ids is not None and list(customer_ids) == ["CUST-01", "CUST-02", "CUST-03"]
    assert list(group_df.columns) == ["gender", "SeniorCitizen"]
    assert y is not None and list(y) == [1, 0, 0]

    # IDs, protected attributes, and target must be excluded from X
    for forbidden in ("customerID", "customer_id", "gender", "SeniorCitizen", "Churn", "churn"):
        assert forbidden not in X.columns

    eng = TelcoFeatureEngineer().fit(X)
    transformed = eng.transform(X)

    assert list(transformed["tenure_group"]) == ["0-12m", "13-24m", "49+m"]
    assert list(transformed["addon_count"]) == [2, 3, 0]
    assert list(transformed["avg_monthly_spend"]) == [60.0, 90.0, 25.0]
    assert list(transformed["contract_months"]) == [1, 12, 24]
    assert list(transformed["is_month_to_month"]) == [1, 0, 0]
    assert list(transformed["is_auto_pay"]) == [0, 1, 1]
    assert list(transformed["is_electronic_check"]) == [1, 0, 0]
    assert list(transformed["is_paperless"]) == [1, 0, 0]
    assert list(transformed["has_internet"]) == [1, 1, 0]
    assert list(transformed["has_phone"]) == [1, 0, 1]
    assert list(transformed["has_partner_or_dependents"]) == [1, 0, 1]


def test_split_excludes_post_outcome_leakage_columns() -> None:
    """Post-outcome columns and targets never enter the model feature matrix."""
    df = _sample_df()
    df["Churn Score"] = [99, 10, 5]
    df["Churn Reason"] = ["Price", "", ""]

    X, _, _, _ = split_features_target_and_ids(df)
    assert "Churn Score" not in X.columns
    assert "Churn Reason" not in X.columns
    assert "Churn" not in X.columns


def test_preprocessing_pipeline_handles_unknowns_and_prevents_test_leakage() -> None:
    """Pipeline fits strictly on train data, handles unseen categories, and avoids test leakage."""
    df = _sample_df()
    X, _, _, _ = split_features_target_and_ids(df)

    train_X = X.iloc[:2].copy()
    test_row = X.iloc[[2]].copy()
    test_row["Contract"] = "Five year"  # unseen category at inference
    test_row["TotalCharges"] = np.nan  # missing numeric at inference

    pipe = build_preprocessing_pipeline()
    pipe.fit(train_X)

    out_train = pipe.transform(train_X)
    out_test_single = pipe.transform(test_row)

    # Appending another extreme test row must not change out_test_single (no test leakage)
    extreme_row = test_row.copy()
    extreme_row["MonthlyCharges"] = 99999.0
    out_test_pair = pipe.transform(pd.concat([test_row, extreme_row], ignore_index=True))

    assert np.allclose(out_test_single[0], out_test_pair[0])
    assert not np.isnan(out_train).any()
    assert not np.isnan(out_test_single).any()

    names = get_transformed_feature_names(pipe)
    assert len(names) == out_train.shape[1]
    assert all("customerID" not in n and "Churn" not in n for n in names)


def test_eda_report_on_real_dataset() -> None:
    """EDA computation on the full Telco dataset yields exact, complete, non-empty sections."""
    ingested = load_and_validate_csv(REAL_CSV_PATH)
    report = compute_eda_report(pd.DataFrame(ingested.records))

    assert report["empty"] is False
    assert report["summary"]["total_customers"] == 7043
    assert report["summary"]["duplicate_customer_ids"] == 0
    assert report["summary"]["churn_percentage"] == 26.54
    assert len(report["demographics"]["by_gender"]) == 2
    assert len(report["demographics"]["by_senior_citizen"]) == 2
    assert len(report["contracts_and_payments"]["by_contract"]) == 3
    assert len(report["contracts_and_payments"]["by_payment_method"]) == 4
    assert len(report["services"]["by_internet_service"]) == 3
    assert len(report["financial_and_tenure"]["by_tenure_group"]) == 4
    assert len(report["correlations"]["top_with_churn"]) >= 5
