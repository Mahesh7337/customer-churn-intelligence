import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import (
    build_churn_by_tenure_chart,
    build_churn_distribution_donut,
    build_churn_rate_bar_chart,
    build_correlation_heatmap,
    build_numeric_churn_histogram,
    build_target_correlation_bar,
)
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


def render() -> None:
    """Render the Exploratory Data Analysis & Feature Engineering page."""
    health = fetch_health_or_render_error("eda")
    model_version = health.get("model_version") if health else None
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    if not dataset_loaded:
        render_page_header(
            title="Exploratory Data Analysis",
            description="Data quality audit, churn driver patterns, correlations, and engineered features.",
            data_as_of=None,
            model_version=model_version,
            action_label="Settings",
            action_page="views/settings.py",
        )
        render_empty_state(
            title="Dataset required for EDA",
            reason="Ingest the Telco Customer Churn CSV first to compute live EDA and feature summaries.",
            action_label="Go to Settings",
            action_page="views/settings.py",
        )
        return

    try:
        report = get_api_client().get_eda_report()
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key="retry_eda_report")
        return

    if report.get("empty"):
        render_empty_state(
            title="No customer records found",
            reason="Ingest customer rows before inspecting exploratory analytics.",
        )
        return

    summary = report["summary"]
    total_rows = summary["total_customers"]
    ingested_at = report.get("last_ingested_at")
    data_as_of = ingested_at[:10] if ingested_at else "Ingested"

    render_page_header(
        title="Exploratory Data Analysis",
        description="Data quality audit, churn driver patterns, correlations, and engineered features.",
        data_as_of=data_as_of,
        model_version=model_version,
        action_label="Overview",
        action_page="views/overview.py",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card(
            "Dataset rows",
            value=f"{total_rows:,}",
            note=f"{summary['unique_customer_ids']:,} unique IDs",
        )
    with k2:
        kpi_card(
            "Duplicate customer IDs",
            value=f"{summary['duplicate_customer_ids']:,}",
            note="Deduplicated during ingestion",
        )
    with k3:
        kpi_card(
            "Observed churn rate",
            value=f"{summary['churn_percentage']:.2f}%",
            note=f"{summary['churned_customers']:,} churned · {summary['non_churned_customers']:,} retained",
        )
    with k4:
        kpi_card(
            "Tenure = 0 accounts",
            value=f"{summary['tenure_zero_customers']:,}",
            note="Blank TotalCharges coerced to 0.0",
        )

    tabs = st.tabs(
        [
            "Churn & Demographics",
            "Services & Contracts",
            "Financial & Tenure",
            "Correlations & Features",
            "Data Quality Audit",
        ]
    )

    source_label = "customers table via /api/v1/datasets/eda"

    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            render_chart_card(
                key="eda_churn_dist",
                title="Overall churn distribution",
                subtitle="Observed share of retained vs churned subscribers",
                fig=build_churn_distribution_donut(report["churn_distribution"]),
                source=source_label,
                row_count=total_rows,
            )
        with c2:
            render_chart_card(
                key="eda_senior",
                title="Churn rate by senior citizen status",
                subtitle="Excluded from model training features; monitored for group fairness",
                fig=build_churn_rate_bar_chart(
                    report["demographics"]["by_senior_citizen"], "Senior status"
                ),
                source=source_label,
                row_count=total_rows,
            )

        render_chart_card(
            key="eda_gender",
            title="Churn rate by gender",
            subtitle="Demographic comparison (excluded from model features by default)",
            fig=build_churn_rate_bar_chart(report["demographics"]["by_gender"], "Gender"),
            source=source_label,
            row_count=total_rows,
        )

    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            render_chart_card(
                key="eda_contract",
                title="Churn rate by contract type",
                subtitle="Commitment length vs observed churn",
                fig=build_churn_rate_bar_chart(
                    report["contracts_and_payments"]["by_contract"], "Contract type"
                ),
                source=source_label,
                row_count=total_rows,
            )
        with c2:
            render_chart_card(
                key="eda_payment",
                title="Churn rate by payment method",
                subtitle="Manual vs automatic billing channels",
                fig=build_churn_rate_bar_chart(
                    report["contracts_and_payments"]["by_payment_method"], "Payment method"
                ),
                source=source_label,
                row_count=total_rows,
            )

        c3, c4 = st.columns(2)
        with c3:
            render_chart_card(
                key="eda_internet",
                title="Churn rate by internet service",
                subtitle="DSL vs Fiber optic vs No internet",
                fig=build_churn_rate_bar_chart(
                    report["services"]["by_internet_service"], "Internet service"
                ),
                source=source_label,
                row_count=total_rows,
            )
        with c4:
            render_chart_card(
                key="eda_addons",
                title="Churn rate by active add-on count",
                subtitle="Engineered addon_count (0 to 6 optional services)",
                fig=build_churn_rate_bar_chart(
                    report["services"]["by_addon_count"], "Active add-on services"
                ),
                source=source_label,
                row_count=total_rows,
            )

        c5, c6 = st.columns(2)
        with c5:
            render_chart_card(
                key="eda_tech_support",
                title="Churn rate by tech support",
                subtitle="Impact of TechSupport add-on subscription",
                fig=build_churn_rate_bar_chart(
                    report["services"]["by_tech_support"], "Tech support"
                ),
                source=source_label,
                row_count=total_rows,
            )
        with c6:
            render_chart_card(
                key="eda_online_security",
                title="Churn rate by online security",
                subtitle="Impact of OnlineSecurity add-on subscription",
                fig=build_churn_rate_bar_chart(
                    report["services"]["by_online_security"], "Online security"
                ),
                source=source_label,
                row_count=total_rows,
            )

    with tabs[2]:
        fin = report["financial_and_tenure"]
        c1, c2 = st.columns(2)
        with c1:
            render_chart_card(
                key="eda_mc_hist",
                title="Monthly charges vs churn",
                subtitle="Stacked distribution of MonthlyCharges by churn outcome",
                fig=build_numeric_churn_histogram(
                    fin["monthly_charges"]["histogram"], "Monthly charges ($)"
                ),
                source=source_label,
                row_count=total_rows,
            )
        with c2:
            render_chart_card(
                key="eda_tenure_hist",
                title="Tenure vs churn",
                subtitle="Stacked distribution of tenure (months) by churn outcome",
                fig=build_numeric_churn_histogram(
                    fin["tenure"]["histogram"], "Tenure (months)"
                ),
                source=source_label,
                row_count=total_rows,
            )

        c3, c4 = st.columns(2)
        with c3:
            render_chart_card(
                key="eda_tc_hist",
                title="Total charges distribution",
                subtitle="Cumulative billed charges across retained and churned customers",
                fig=build_numeric_churn_histogram(
                    fin["total_charges"]["histogram"], "Total charges ($)"
                ),
                source=source_label,
                row_count=total_rows,
            )
        with c4:
            render_chart_card(
                key="eda_tenure_band",
                title="Churn rate by tenure group",
                subtitle="Engineered tenure_group cohort churn rate",
                fig=build_churn_by_tenure_chart(fin["by_tenure_group"]),
                source=source_label,
                row_count=total_rows,
            )

        st.subheader("Financial & Tenure Summary by Churn Status")
        stats_rows = []
        for metric_name, key in [
            ("MonthlyCharges ($)", "monthly_charges"),
            ("TotalCharges ($)", "total_charges"),
            ("Tenure (months)", "tenure"),
        ]:
            for outcome, vals in fin[key].get("by_churn", {}).items():
                stats_rows.append({"Feature": metric_name, "Outcome": outcome, **vals})
        if stats_rows:
            st.dataframe(pd.DataFrame(stats_rows), width="stretch", hide_index=True)

    with tabs[3]:
        corrs = report["correlations"]
        c1, c2 = st.columns([7, 5])
        with c1:
            render_chart_card(
                key="eda_corr_heatmap",
                title="Numeric & engineered feature correlation matrix",
                subtitle="Pearson correlations computed across persisted customer records",
                fig=build_correlation_heatmap(corrs["columns"], corrs["matrix"]),
                source=source_label,
                row_count=total_rows,
            )
        with c2:
            render_chart_card(
                key="eda_corr_target",
                title="Top linear correlations with Churn",
                subtitle="Ranked by absolute Pearson r (observational, not causal)",
                fig=build_target_correlation_bar(corrs["top_with_churn"]),
                source=source_label,
                row_count=total_rows,
            )

        st.subheader("Engineered Features Summary (Leak-Free Pipeline)")
        feat_info = report["feature_engineering"]
        st.caption(
            "Excluded from model features to prevent leakage or protected-attribute bias: "
            + ", ".join(f"`{col}`" for col in feat_info["excluded_from_model"])
        )
        st.dataframe(
            pd.DataFrame(feat_info["engineered_features"]),
            width="stretch",
            hide_index=True,
        )

    with tabs[4]:
        dq = report["data_quality"]
        st.subheader("Missing Values in Persisted Customers")
        if dq["missing_values"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Column": col, "Missing count": cnt}
                        for col, cnt in dq["missing_values"].items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.success("Zero missing values remain after Phase 1 ingestion cleaning.")

        st.subheader("Numeric Outlier Analysis (1.5 x IQR Rule)")
        st.dataframe(pd.DataFrame(dq["outliers"]), width="stretch", hide_index=True)

        st.subheader("Documented Data Cleaning Decisions")
        st.dataframe(
            pd.DataFrame(dq["cleaning_decisions"]),
            width="stretch",
            hide_index=True,
        )


render()
