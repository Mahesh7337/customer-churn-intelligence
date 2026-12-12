from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.features import TelcoFeatureEngineer, assign_tenure_group, normalize_to_canonical_df

TENURE_BAND_ORDER = ["0-12m", "13-24m", "25-48m", "49+m"]

CLEANING_DECISIONS = [
    {
        "column": "TotalCharges",
        "issue": "Blank strings in raw CSV for tenure = 0 customers",
        "decision": "Convert to numeric float; coerce blank values to 0.0 when tenure = 0 and preserve null for tenure > 0 (median-imputed inside training/inference pipeline).",
    },
    {
        "column": "customerID",
        "issue": "Potential empty or duplicate identifiers",
        "decision": "Trim whitespace, enforce <= 20 chars, reject duplicates on ingestion, and exclude from model feature matrices.",
    },
    {
        "column": "SeniorCitizen & Churn",
        "issue": "Mixed integer/text encoding (0/1 and Yes/No)",
        "decision": "Normalize SeniorCitizen to boolean and map Churn Yes/No to True/False (1/0).",
    },
    {
        "column": "gender & SeniorCitizen",
        "issue": "Protected demographic attributes",
        "decision": "Retain for EDA and fairness/group checks; exclude from default model training features.",
    },
    {
        "column": "Service add-ons",
        "issue": "Consistency with base PhoneService / InternetService",
        "decision": "Enforce 'No phone service' / 'No internet service' alignment during ingestion validation.",
    },
]


def _map_churn_binary(series: pd.Series) -> pd.Series:
    """Map boolean or Yes/No churn values into 1/0 integers."""
    return series.map({"Yes": 1, "No": 0, True: 1, False: 0})


def _grouped_churn_breakdown(
    df: pd.DataFrame,
    group_col: str,
    ordered_labels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute customer counts, churn counts, and churn rate (%) per category."""
    if df.empty or group_col not in df.columns:
        return []

    grouped = (
        df.assign(_churn_num=_map_churn_binary(df["Churn"]))
        .groupby(group_col, dropna=False)
        .agg(
            total=("_churn_num", "size"),
            labeled=("_churn_num", "count"),
            churned=("_churn_num", "sum"),
        )
        .reset_index()
    )
    if ordered_labels:
        order_idx = {label: idx for idx, label in enumerate(ordered_labels)}
        grouped["_order"] = grouped[group_col].map(lambda val: order_idx.get(str(val), 999))
        grouped = grouped.sort_values("_order").drop(columns=["_order"])

    records: list[dict[str, Any]] = []
    for _, row in grouped.iterrows():
        labeled = int(row["labeled"])
        churned = int(row["churned"])
        rate = round((churned / labeled) * 100.0, 2) if labeled > 0 else None
        records.append(
            {
                "group": str(row[group_col]),
                "total": int(row["total"]),
                "churned": churned,
                "non_churned": labeled - churned,
                "churn_rate": rate,
            }
        )
    return records


def _numeric_distribution_by_churn(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Compute distribution quantiles and histogram bins split by churn outcome."""
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if series.empty:
        return {"overall": {}, "by_churn": {}, "histogram": []}

    def _summary(vals: pd.Series) -> dict[str, float]:
        return {
            "count": int(len(vals)),
            "mean": round(float(vals.mean()), 2),
            "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 2),
            "min": round(float(vals.min()), 2),
            "q1": round(float(vals.quantile(0.25)), 2),
            "median": round(float(vals.median()), 2),
            "q3": round(float(vals.quantile(0.75)), 2),
            "max": round(float(vals.max()), 2),
        }

    churn_bool = _map_churn_binary(df["Churn"]).map({1: "Churned", 0: "Retained"})
    by_churn: dict[str, dict[str, float]] = {}
    for label in ("Retained", "Churned"):
        subset = pd.to_numeric(df.loc[churn_bool == label, col], errors="coerce").dropna()
        if not subset.empty:
            by_churn[label] = _summary(subset)

    counts, edges = np.histogram(series, bins=12)
    hist_bins: list[dict[str, Any]] = []
    for i in range(len(counts)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        in_bin = (pd.to_numeric(df[col], errors="coerce") >= lo) & (
            pd.to_numeric(df[col], errors="coerce") <= hi
            if i == len(counts) - 1
            else pd.to_numeric(df[col], errors="coerce") < hi
        )
        churned_cnt = int((in_bin & (churn_bool == "Churned")).sum())
        retained_cnt = int((in_bin & (churn_bool == "Retained")).sum())
        hist_bins.append(
            {
                "bin_label": f"{lo:.0f}-{hi:.0f}",
                "bin_start": round(lo, 2),
                "bin_end": round(hi, 2),
                "total": int(counts[i]),
                "churned": churned_cnt,
                "retained": retained_cnt,
            }
        )

    return {
        "overall": _summary(series),
        "by_churn": by_churn,
        "histogram": hist_bins,
    }


def _outlier_summary(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """Detect IQR-based outliers across numeric features without mutating data."""
    rows: list[dict[str, Any]] = []
    for col in columns:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        q1 = float(vals.quantile(0.25))
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((vals < lower) | (vals > upper)).sum())
        rows.append(
            {
                "feature": col,
                "q1": round(q1, 2),
                "median": round(float(vals.median()), 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_fence": round(lower, 2),
                "upper_fence": round(upper, 2),
                "outlier_count": outlier_count,
                "outlier_pct": round((outlier_count / len(vals)) * 100.0, 2),
            }
        )
    return rows


def compute_eda_report(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Run complete EDA, data-quality checks, and feature-engineering summaries on real data."""
    df = normalize_to_canonical_df(raw_df)
    if df.empty:
        return {"empty": True, "total_customers": 0}

    engineer = TelcoFeatureEngineer()
    eng_df = engineer.fit_transform(df)
    df_with_eng = df.copy()
    df_with_eng["tenure_group"] = assign_tenure_group(df_with_eng["tenure"])
    df_with_eng["addon_count"] = eng_df["addon_count"]
    df_with_eng["avg_monthly_spend"] = eng_df["avg_monthly_spend"]
    df_with_eng["is_auto_pay"] = eng_df["is_auto_pay"]
    df_with_eng["is_month_to_month"] = eng_df["is_month_to_month"]
    df_with_eng["charges_per_service"] = eng_df["charges_per_service"]
    df_with_eng["senior_label"] = df_with_eng["SeniorCitizen"].map(
        {True: "Senior (1)", False: "Non-Senior (0)"}
    )

    churn_num = _map_churn_binary(df_with_eng["Churn"])
    total_rows = int(len(df_with_eng))
    unique_ids = int(df_with_eng["customerID"].nunique())
    duplicate_ids = total_rows - unique_ids

    missing_values = {
        col: int(df[col].isna().sum())
        for col in df.columns
        if int(df[col].isna().sum()) > 0
    }
    tenure_zero_count = int((pd.to_numeric(df["tenure"], errors="coerce") == 0).sum())

    churned_count = int((churn_num == 1).sum())
    retained_count = int((churn_num == 0).sum())
    labeled_count = churned_count + retained_count
    churn_rate = round((churned_count / labeled_count) * 100.0, 2) if labeled_count > 0 else None

    # Correlations on numeric + engineered numeric + target
    corr_frame = pd.DataFrame(
        {
            "tenure": pd.to_numeric(df_with_eng["tenure"], errors="coerce"),
            "MonthlyCharges": pd.to_numeric(df_with_eng["MonthlyCharges"], errors="coerce"),
            "TotalCharges": pd.to_numeric(df_with_eng["TotalCharges"], errors="coerce"),
            "SeniorCitizen": df_with_eng["SeniorCitizen"].astype(int),
            "addon_count": df_with_eng["addon_count"].astype(float),
            "avg_monthly_spend": df_with_eng["avg_monthly_spend"].astype(float),
            "charges_per_service": df_with_eng["charges_per_service"].astype(float),
            "is_month_to_month": df_with_eng["is_month_to_month"].astype(float),
            "is_auto_pay": df_with_eng["is_auto_pay"].astype(float),
            "Churn": churn_num.astype(float),
        }
    )
    corr_matrix = corr_frame.corr().round(3)
    corr_cols = list(corr_matrix.columns)
    corr_values = corr_matrix.fillna(0.0).values.tolist()

    target_corrs = (
        corr_matrix["Churn"]
        .drop(labels=["Churn"])
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    top_correlations = [
        {"feature": str(feat), "correlation": round(float(val), 3)}
        for feat, val in target_corrs.items()
    ]

    engineered_summary = [
        {
            "feature": col,
            "type": "numeric",
            "mean": round(float(eng_df[col].mean()), 2),
            "median": round(float(eng_df[col].median()), 2),
            "min": round(float(eng_df[col].min()), 2),
            "max": round(float(eng_df[col].max()), 2),
        }
        for col in [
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
    ]

    return {
        "empty": False,
        "summary": {
            "total_customers": total_rows,
            "unique_customer_ids": unique_ids,
            "duplicate_customer_ids": duplicate_ids,
            "churned_customers": churned_count,
            "non_churned_customers": retained_count,
            "churn_percentage": churn_rate,
            "tenure_zero_customers": tenure_zero_count,
        },
        "data_quality": {
            "missing_values": missing_values,
            "duplicate_customer_ids": duplicate_ids,
            "outliers": _outlier_summary(df, ["tenure", "MonthlyCharges", "TotalCharges"]),
            "cleaning_decisions": CLEANING_DECISIONS,
        },
        "churn_distribution": [
            {
                "label": "Retained (No)",
                "count": retained_count,
                "percentage": round((retained_count / labeled_count) * 100.0, 2)
                if labeled_count
                else 0.0,
            },
            {
                "label": "Churned (Yes)",
                "count": churned_count,
                "percentage": churn_rate or 0.0,
            },
        ],
        "demographics": {
            "by_gender": _grouped_churn_breakdown(df_with_eng, "gender"),
            "by_senior_citizen": _grouped_churn_breakdown(df_with_eng, "senior_label"),
        },
        "services": {
            "by_internet_service": _grouped_churn_breakdown(df_with_eng, "InternetService"),
            "by_addon_count": _grouped_churn_breakdown(
                df_with_eng.assign(addon_count_str=df_with_eng["addon_count"].astype(str)),
                "addon_count_str",
                ordered_labels=[str(i) for i in range(7)],
            ),
            "by_tech_support": _grouped_churn_breakdown(df_with_eng, "TechSupport"),
            "by_online_security": _grouped_churn_breakdown(df_with_eng, "OnlineSecurity"),
        },
        "contracts_and_payments": {
            "by_contract": _grouped_churn_breakdown(
                df_with_eng,
                "Contract",
                ordered_labels=["Month-to-month", "One year", "Two year"],
            ),
            "by_payment_method": _grouped_churn_breakdown(df_with_eng, "PaymentMethod"),
            "by_paperless_billing": _grouped_churn_breakdown(df_with_eng, "PaperlessBilling"),
        },
        "financial_and_tenure": {
            "by_tenure_group": _grouped_churn_breakdown(
                df_with_eng, "tenure_group", ordered_labels=TENURE_BAND_ORDER
            ),
            "monthly_charges": _numeric_distribution_by_churn(df_with_eng, "MonthlyCharges"),
            "total_charges": _numeric_distribution_by_churn(df_with_eng, "TotalCharges"),
            "tenure": _numeric_distribution_by_churn(df_with_eng, "tenure"),
        },
        "correlations": {
            "columns": corr_cols,
            "matrix": corr_values,
            "top_with_churn": top_correlations,
        },
        "feature_engineering": {
            "excluded_from_model": ["customerID", "gender", "SeniorCitizen"],
            "engineered_features": engineered_summary,
            "tenure_groups": _grouped_churn_breakdown(
                df_with_eng, "tenure_group", ordered_labels=TENURE_BAND_ORDER
            ),
        },
    }
