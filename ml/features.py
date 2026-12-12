from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DB_TO_CANONICAL_COLUMNS: dict[str, str] = {
    "customer_id": "customerID",
    "gender": "gender",
    "senior_citizen": "SeniorCitizen",
    "partner": "Partner",
    "dependents": "Dependents",
    "tenure": "tenure",
    "phone_service": "PhoneService",
    "multiple_lines": "MultipleLines",
    "internet_service": "InternetService",
    "online_security": "OnlineSecurity",
    "online_backup": "OnlineBackup",
    "device_protection": "DeviceProtection",
    "tech_support": "TechSupport",
    "streaming_tv": "StreamingTV",
    "streaming_movies": "StreamingMovies",
    "contract": "Contract",
    "paperless_billing": "PaperlessBilling",
    "payment_method": "PaymentMethod",
    "monthly_charges": "MonthlyCharges",
    "total_charges": "TotalCharges",
    "churn": "Churn",
}

CANONICAL_TO_DB_COLUMNS: dict[str, str] = {v: k for k, v in DB_TO_CANONICAL_COLUMNS.items()}

DEFAULT_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

DEFAULT_RAW_NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

DEFAULT_RAW_CATEGORICAL = [
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

DEFAULT_ENGINEERED_NUMERIC = [
    "addon_count",
    "avg_monthly_spend",
    "charges_per_service",
    "contract_months",
    "has_internet",
    "has_phone",
    "is_month_to_month",
    "is_auto_pay",
    "is_electronic_check",
    "is_paperless",
    "has_partner_or_dependents",
]

DEFAULT_ENGINEERED_CATEGORICAL = ["tenure_group"]

CONTRACT_MONTHS_MAP = {
    "Month-to-month": 1,
    "One year": 12,
    "Two year": 24,
}


def normalize_to_canonical_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize snake_case DB/API column names to canonical Telco schema names."""
    renamed = df.copy()
    rename_map = {
        col: DB_TO_CANONICAL_COLUMNS[col]
        for col in renamed.columns
        if col in DB_TO_CANONICAL_COLUMNS and DB_TO_CANONICAL_COLUMNS[col] not in renamed.columns
    }
    if rename_map:
        renamed = renamed.rename(columns=rename_map)
    return renamed


def assign_tenure_group(tenure_series: pd.Series) -> pd.Series:
    """Map numeric tenure in months into interpretable cohort labels."""
    numeric = pd.to_numeric(tenure_series, errors="coerce").fillna(0).astype(int)
    conditions = [
        numeric <= 12,
        (numeric >= 13) & (numeric <= 24),
        (numeric >= 25) & (numeric <= 48),
        numeric >= 49,
    ]
    choices = ["0-12m", "13-24m", "25-48m", "49+m"]
    return pd.Series(np.select(conditions, choices, default="49+m"), index=tenure_series.index)


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-level feature engineering transformer safe against target leakage."""

    def __init__(
        self,
        raw_numeric_features: list[str] | None = None,
        raw_categorical_features: list[str] | None = None,
        addon_columns: list[str] | None = None,
        drop_columns: list[str] | None = None,
    ) -> None:
        self.raw_numeric_features = raw_numeric_features
        self.raw_categorical_features = raw_categorical_features
        self.addon_columns = addon_columns
        self.drop_columns = drop_columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TelcoFeatureEngineer":
        """Fit is stateless because every engineered feature is derived per row."""
        self.numeric_columns_ = list(self.raw_numeric_features or DEFAULT_RAW_NUMERIC) + list(
            DEFAULT_ENGINEERED_NUMERIC
        )
        self.categorical_columns_ = list(
            self.raw_categorical_features or DEFAULT_RAW_CATEGORICAL
        ) + list(DEFAULT_ENGINEERED_CATEGORICAL)
        self.output_columns_ = self.numeric_columns_ + self.categorical_columns_
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw customer attributes into leak-free model input features."""
        df = normalize_to_canonical_df(X)
        addons = list(self.addon_columns or DEFAULT_ADDON_COLUMNS)

        tenure = pd.to_numeric(df["tenure"], errors="coerce")
        monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        total = pd.to_numeric(df["TotalCharges"], errors="coerce")

        # Safe average monthly spend: TotalCharges / tenure when tenure > 0 and TotalCharges present
        safe_avg_spend = np.where(
            (tenure > 0) & total.notna(),
            total / tenure,
            monthly,
        )

        addon_count = pd.Series(0, index=df.index, dtype=int)
        for col in addons:
            if col in df.columns:
                addon_count = addon_count + (df[col].astype(str).str.strip() == "Yes").astype(int)

        has_internet = (df["InternetService"].astype(str).str.strip() != "No").astype(int)
        has_phone = (df["PhoneService"].astype(str).str.strip() == "Yes").astype(int)
        is_month_to_month = (df["Contract"].astype(str).str.strip() == "Month-to-month").astype(int)
        contract_months = (
            df["Contract"].astype(str).str.strip().map(CONTRACT_MONTHS_MAP).fillna(1).astype(int)
        )
        payment_str = df["PaymentMethod"].astype(str).str.strip()
        is_auto_pay = payment_str.str.contains("(automatic)", regex=False).astype(int)
        is_electronic_check = (payment_str == "Electronic check").astype(int)
        is_paperless = (df["PaperlessBilling"].astype(str).str.strip() == "Yes").astype(int)
        has_partner_or_dependents = (
            (df["Partner"].astype(str).str.strip() == "Yes")
            | (df["Dependents"].astype(str).str.strip() == "Yes")
        ).astype(int)
        charges_per_service = monthly / (1 + addon_count + has_phone + has_internet)

        engineered = df.copy()
        engineered["tenure"] = tenure
        engineered["MonthlyCharges"] = monthly
        engineered["TotalCharges"] = total
        engineered["addon_count"] = addon_count
        engineered["avg_monthly_spend"] = np.round(safe_avg_spend, 4)
        engineered["charges_per_service"] = np.round(charges_per_service, 4)
        engineered["contract_months"] = contract_months
        engineered["has_internet"] = has_internet
        engineered["has_phone"] = has_phone
        engineered["is_month_to_month"] = is_month_to_month
        engineered["is_auto_pay"] = is_auto_pay
        engineered["is_electronic_check"] = is_electronic_check
        engineered["is_paperless"] = is_paperless
        engineered["has_partner_or_dependents"] = has_partner_or_dependents
        engineered["tenure_group"] = assign_tenure_group(tenure)

        cols_to_select = list(getattr(self, "output_columns_", []))
        if not cols_to_select:
            cols_to_select = (
                list(self.raw_numeric_features or DEFAULT_RAW_NUMERIC)
                + list(DEFAULT_ENGINEERED_NUMERIC)
                + list(self.raw_categorical_features or DEFAULT_RAW_CATEGORICAL)
                + list(DEFAULT_ENGINEERED_CATEGORICAL)
            )
        return engineered[cols_to_select]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return ordered feature column names output by transform()."""
        cols = getattr(
            self,
            "output_columns_",
            list(self.raw_numeric_features or DEFAULT_RAW_NUMERIC)
            + list(DEFAULT_ENGINEERED_NUMERIC)
            + list(self.raw_categorical_features or DEFAULT_RAW_CATEGORICAL)
            + list(DEFAULT_ENGINEERED_CATEGORICAL),
        )
        return np.asarray(cols, dtype=object)
