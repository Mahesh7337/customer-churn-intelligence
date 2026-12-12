import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


def render() -> None:
    """Render the Settings and System About page."""
    health = fetch_health_or_render_error("settings")
    model_version = health.get("model_version") if health else None
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    render_page_header(
        title="Settings",
        description="Configuration status, dataset diagnostics, and analytical limitations.",
        data_as_of="Ingested" if dataset_loaded else None,
        model_version=model_version,
    )

    tabs = st.tabs(["Portfolio Summary", "Dataset Limitations", "Configuration"])

    with tabs[0]:
        st.subheader("Ingested Customer Portfolio Summary")
        if dataset_loaded:
            try:
                stats = get_api_client().get_dataset_stats()
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    kpi_card("Total customers", value=f"{stats['total_customers']:,}")
                with c2:
                    kpi_card("Churned customers", value=f"{stats['churned_customers']:,}")
                with c3:
                    pct = stats.get("churn_percentage")
                    kpi_card("Churn %", value=f"{pct:.2f}%" if pct is not None else None)
                with c4:
                    avg_mc = stats.get("avg_monthly_charges")
                    kpi_card(
                        "Avg monthly charges",
                        value=f"${avg_mc:,.2f}" if avg_mc is not None else None,
                    )
            except APIError as exc:
                st.warning(exc.message)
        else:
            st.info(
                "No customer dataset is loaded yet. Run `python backend/scripts/ingest.py` to load the dataset."
            )

    with tabs[1]:
        st.subheader("Dataset & Analytical Limitations")
        st.markdown(
            """
            - **Single static snapshot:** IBM Telco is a single snapshot of a fictional telecom company with no event dates, historical trends, or time-based validation.
            - **No forward time horizon:** The churn label has no defined forward-looking window, so predictions must not be interpreted as "will churn in 30 days".
            - **Monitoring boundary:** Drift monitoring compares only new predictions submitted to this application against the training data baseline.
            - **Advisory retention actions:** Retention actions are rule-based suggestions; nothing in this platform proves they reduce churn without controlled outcome tracking.
            """
        )

    with tabs[2]:
        st.subheader("Platform Configuration")
        st.info(
            "Risk classification thresholds and retention rules are configurable from Retention Recommendations and backend configuration."
        )


render()
