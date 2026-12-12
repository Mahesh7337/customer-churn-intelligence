import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import (
    build_churn_by_tenure_chart,
    build_churn_rate_bar_chart,
    build_risk_split_donut,
    build_shap_importance_bar,
)
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.export import dict_to_csv_bytes
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


def _build_summary_csv(summary: dict) -> bytes:
    keys = (
        "total_customers",
        "churned_customers",
        "non_churned_customers",
        "churn_percentage",
        "avg_monthly_charges",
        "avg_tenure",
        "high_risk_active_customers",
        "monthly_revenue_at_risk",
    )
    return dict_to_csv_bytes([(key, summary.get(key)) for key in keys])


def render() -> None:
    """Render the Executive Overview page using live API dataset and model metrics."""
    health = fetch_health_or_render_error("overview")
    model_version = health.get("model_version") if health else None
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    if not dataset_loaded:
        render_page_header(
            title="Executive Overview",
            description="Portfolio churn exposure, retention priorities, and primary drivers.",
            data_as_of=None,
            model_version=model_version,
            action_label="Settings",
            action_page="views/settings.py",
        )
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi_card("Total customers", value=None, missing="ingested customer dataset")
        with k2:
            kpi_card("Observed churn rate", value=None, missing="ingested customer labels")
        with k3:
            kpi_card("Avg monthly charges", value=None, missing="ingested customer dataset")
        with k4:
            kpi_card(
                "High-risk active customers",
                value=None,
                missing="active model baseline scores",
            )
        render_empty_state(
            title="No customer dataset loaded yet",
            reason="Ingest the Telco Customer Churn CSV to populate portfolio KPIs and charts.",
            action_label="Go to Settings",
            action_page="views/settings.py",
        )
        return

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([2, 2, 2, 1], vertical_alignment="bottom")
        contract_opts = ["All", "Month-to-month", "One year", "Two year"]
        tenure_opts = ["All", "0-12m", "13-24m", "25-48m", "49+m"]
        internet_opts = ["All", "DSL", "Fiber optic", "No"]

        with f1:
            selected_contract = st.selectbox("Contract", contract_opts, key="ov_contract")
        with f2:
            selected_tenure = st.selectbox("Tenure band", tenure_opts, key="ov_tenure")
        with f3:
            selected_internet = st.selectbox("Internet service", internet_opts, key="ov_internet")
        with f4:
            if st.button("Reset", width="stretch", key="ov_reset"):
                st.session_state["ov_contract"] = "All"
                st.session_state["ov_tenure"] = "All"
                st.session_state["ov_internet"] = "All"
                st.rerun()

    contract_param = None if selected_contract == "All" else selected_contract
    tenure_param = None if selected_tenure == "All" else selected_tenure
    internet_param = None if selected_internet == "All" else selected_internet

    try:
        summary = get_api_client().get_dashboard_summary(
            contract=contract_param,
            tenure_band=tenure_param,
            internet_service=internet_param,
        )
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key="retry_overview_summary")
        return

    ingested_stamp = summary.get("last_ingested_at")
    data_as_of = ingested_stamp[:10] if ingested_stamp else "Ingested"

    render_page_header(
        title="Executive Overview",
        description="Portfolio churn exposure, retention priorities, and primary drivers.",
        data_as_of=data_as_of,
        model_version=model_version,
        action_label="Predict Churn" if model_version else "View Customers",
        action_page="views/predict.py" if model_version else "views/customers.py",
    )

    total_customers = summary["total_customers"]
    churned = summary["churned_customers"]
    non_churned = summary["non_churned_customers"]
    churn_pct = summary["churn_percentage"]
    avg_monthly = summary["avg_monthly_charges"]
    currency = summary.get("currency_symbol", "$")
    high_risk = summary.get("high_risk_active_customers")
    rev_at_risk = summary.get("monthly_revenue_at_risk")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card(
            "Total customers",
            value=f"{total_customers:,}",
            note=f"{churned:,} churned · {non_churned:,} non-churned",
        )
    with k2:
        kpi_card(
            "Observed churn rate",
            value=f"{churn_pct:.2f}%" if churn_pct is not None else None,
            note=f"{churned:,} of {churned + non_churned:,} labeled customers",
            missing="churn labels",
        )
    with k3:
        kpi_card(
            "High-risk active customers",
            value=f"{high_risk:,}" if high_risk is not None else None,
            note="Scored >= 0.60 probability (Churn = No)",
            missing="active model baseline scores",
        )
    with k4:
        kpi_card(
            "Monthly revenue at risk",
            value=f"{currency}{rev_at_risk:,.2f}" if rev_at_risk is not None else None,
            note="Active customers (Churn = No)",
            missing="active model baseline scores",
            estimate=True,
            formula="Sum of (churn probability x MonthlyCharges) over active customers (Churn = No)",
        )

    s1, s2, s3 = st.columns(3)
    with s1:
        kpi_card(
            "Avg monthly charges",
            value=f"{currency}{avg_monthly:,.2f}" if avg_monthly is not None else None,
            note=(
                f"Avg tenure: {summary['avg_tenure']:.1f} months"
                if summary.get("avg_tenure") is not None
                else ""
            ),
            missing="monthly charges",
        )
    with s2:
        kpi_card("Churned customers", value=f"{churned:,}", note="Observed Churn = Yes")
    with s3:
        active_model = summary.get("active_model_summary")
        if active_model:
            kpi_card(
                f"Active Model ({active_model['name']})",
                value=f"PR-AUC {active_model['pr_auc']:.4f}",
                note=(
                    f"Recall: {active_model['recall']:.4f} · "
                    f"ROC-AUC: {active_model['roc_auc']:.4f}"
                ),
            )
        else:
            kpi_card("Active model PR-AUC", value=None, missing="model training")

    if total_customers == 0:
        render_empty_state(
            title="No customers match the selected filters",
            reason="Adjust or reset the filters above to inspect customer segments.",
        )
        return

    c1, c2 = st.columns([7, 5])
    with c1:
        contract_rows = summary.get("churn_by_contract", [])
        fig_contract = (
            build_churn_rate_bar_chart(contract_rows, "Contract type") if contract_rows else None
        )
        render_chart_card(
            key="overview_contract",
            title="Churn rate by contract type",
            subtitle="Observed churn rate across contract lengths",
            fig=fig_contract,
            source="customers table via /api/v1/dashboard/summary",
            row_count=total_customers,
        )
    with c2:
        risk_split = summary.get("risk_split") or []
        fig_risk = build_risk_split_donut(risk_split) if risk_split else None
        render_chart_card(
            key="overview_risk_split",
            title="Active customer risk split",
            subtitle="Distribution across Low, Medium, and High bands",
            fig=fig_risk,
            source="baseline predictions via /api/v1/dashboard/summary",
            row_count=sum(r["count"] for r in risk_split) if risk_split else None,
            missing_reason="baseline model scoring (`python backend/scripts/score_all.py`)",
        )

    c3, c4 = st.columns([6, 6])
    with c3:
        tenure_rows = summary.get("churn_by_tenure_band", [])
        fig_tenure = build_churn_by_tenure_chart(tenure_rows) if tenure_rows else None
        render_chart_card(
            key="overview_tenure",
            title="Churn rate by tenure band",
            subtitle="Observed churn rate by customer tenure cohort",
            fig=fig_tenure,
            source="customers table via /api/v1/dashboard/summary",
            row_count=total_customers,
        )
    with c4:
        internet_rows = summary.get("churn_by_internet_service", [])
        fig_internet = (
            build_churn_rate_bar_chart(internet_rows, "Internet service")
            if internet_rows
            else None
        )
        render_chart_card(
            key="overview_internet",
            title="Churn rate by internet service",
            subtitle="Observed churn rate across service types",
            fig=fig_internet,
            source="customers table via /api/v1/dashboard/summary",
            row_count=total_customers,
        )

    priority = summary.get("priority_customers") or []
    top_drivers = summary.get("top_drivers") or []
    if top_drivers:
        out_space = "log-odds"
        render_chart_card(
            key="overview_top_drivers",
            title="Top global churn drivers (mean |SHAP|)",
            subtitle="Describes the active model's global attributions, not proven causes of churn",
            fig=build_shap_importance_bar(
                top_drivers, output_space=out_space, top_n=8, height=380
            ),
            source="SHAP global summary via /api/v1/dashboard/summary",
            row_count=total_customers,
        )

    if priority:
        st.subheader("Top 10 Priority Active Customers (by Expected Monthly Revenue at Risk)")
        st.dataframe(
            pd.DataFrame(priority),
            width="stretch",
            hide_index=True,
            column_config={
                "customer_id": "Customer ID",
                "contract": "Contract",
                "tenure": "Tenure (mo)",
                "internet_service": "Internet",
                "monthly_charges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                "probability": st.column_config.ProgressColumn(
                    "Churn probability", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "risk_band": "Risk band",
                "expected_revenue_at_risk": st.column_config.NumberColumn(
                    "Expected rev at risk ($)", format="$%.2f"
                ),
            },
        )

    st.download_button(
        label="Export summary CSV",
        data=_build_summary_csv(summary),
        file_name="churn_overview_summary.csv",
        mime="text/csv",
    )


render()
