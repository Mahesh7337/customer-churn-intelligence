import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.export import records_to_csv_bytes
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


@st.dialog("Customer Profile", width="large", position="right")
def _show_customer_drawer(customer_id: str) -> None:
    """Display full attributes for a selected customer from the API."""
    try:
        detail = get_api_client().get_customer(customer_id)
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key="retry_customer_drawer")
        return

    st.subheader(detail["customer_id"])
    st.caption(
        f"Contract: {detail['contract']} · Tenure: {detail['tenure']} months · "
        f"Monthly charges: ${detail['monthly_charges']:,.2f}"
    )
    churn_text = "Yes" if detail.get("churn") is True else "No" if detail.get("churn") is False else "Unknown"
    risk_text = str(detail.get("risk_band") or "Not scored").capitalize()
    prob_val = detail.get("probability")
    prob_text = f"{prob_val * 100:.2f}%" if prob_val is not None else "Not scored"
    st.markdown(f"**Observed Churn:** {churn_text} · **Probability:** {prob_text} · **Risk Band:** {risk_text}")

    if st.button("Explain in SHAP", type="primary", key=f"drawer_explain_{detail['customer_id']}"):
        st.session_state["selected_customer_id"] = detail["customer_id"]
        st.switch_page("views/shap.py")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Account & Billing**")
        st.write(
            {
                "Gender": detail["gender"],
                "Senior Citizen": detail["senior_citizen"],
                "Partner": detail["partner"],
                "Dependents": detail["dependents"],
                "Paperless Billing": detail["paperless_billing"],
                "Payment Method": detail["payment_method"],
                "Total Charges": detail["total_charges"],
            }
        )
    with col_b:
        st.markdown("**Subscribed Services**")
        st.write(
            {
                "Phone Service": detail["phone_service"],
                "Multiple Lines": detail["multiple_lines"],
                "Internet Service": detail["internet_service"],
                "Online Security": detail["online_security"],
                "Online Backup": detail["online_backup"],
                "Device Protection": detail["device_protection"],
                "Tech Support": detail["tech_support"],
                "Streaming TV": detail["streaming_tv"],
                "Streaming Movies": detail["streaming_movies"],
            }
        )


def render() -> None:
    """Render the Customer Management page backed by /api/v1/customers."""
    health = fetch_health_or_render_error("customers")
    model_version = health.get("model_version") if health else None
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    render_page_header(
        title="Customer Management",
        description="Searchable customer register with contract, service, and churn risk context.",
        data_as_of="Ingested" if dataset_loaded else None,
        model_version=model_version,
        action_label="Overview",
        action_page="views/overview.py",
    )

    if not dataset_loaded:
        kpi_card("Matching customers", value=None, missing="ingested customer dataset")
        render_empty_state(
            title="Customer register unavailable",
            reason="No customers are stored in the database yet. Run dataset ingestion first.",
            action_label="Go to Settings",
            action_page="views/settings.py",
        )
        return

    with st.container(border=True):
        f1, f2, f3, f4, f5 = st.columns([2, 1.5, 1.5, 1.5, 1], vertical_alignment="bottom")
        with f1:
            search_id = st.text_input("Search Customer ID", placeholder="e.g. 7590", key="cust_search")
        with f2:
            contract = st.selectbox(
                "Contract",
                ["All", "Month-to-month", "One year", "Two year"],
                key="cust_contract",
            )
        with f3:
            internet = st.selectbox(
                "Internet service",
                ["All", "DSL", "Fiber optic", "No"],
                key="cust_internet",
            )
        with f4:
            sort_choice = st.selectbox(
                "Sort by",
                ["customer_id", "-monthly_charges", "-tenure", "tenure", "monthly_charges"],
                key="cust_sort",
            )
        with f5:
            if st.button("Reset", width="stretch", key="cust_reset"):
                st.session_state["cust_search"] = ""
                st.session_state["cust_contract"] = "All"
                st.session_state["cust_internet"] = "All"
                st.session_state["cust_sort"] = "customer_id"
                st.session_state["cust_page"] = 1
                st.rerun()

    page = int(st.session_state.get("cust_page", 1))
    page_size = 50
    try:
        payload = get_api_client().get_customers(
            search=search_id or None,
            contract=None if contract == "All" else contract,
            internet_service=None if internet == "All" else internet,
            page=page,
            page_size=page_size,
            sort=sort_choice,
        )
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key="retry_customers_list")
        return

    total = payload["total"]
    items = payload["items"]

    kpi_card("Matching customers", value=f"{total:,}", note=f"Showing page {page} ({len(items)} rows)")

    if not items:
        render_empty_state(
            title="No customers match",
            reason="Adjust or reset your search filters to view customer records.",
        )
        return

    df = pd.DataFrame(items)
    df["churn_label"] = df["churn"].map({True: "Yes", False: "No"}).fillna("Unknown")
    df["risk_status"] = df["risk_band"].apply(
        lambda val: str(val).capitalize() if pd.notna(val) and val else "Not scored"
    )
    display_cols = [
        "customer_id",
        "tenure",
        "contract",
        "internet_service",
        "payment_method",
        "monthly_charges",
        "total_charges",
        "probability",
        "risk_status",
        "churn_label",
    ]
    event = st.dataframe(
        df[display_cols],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "customer_id": "Customer ID",
            "tenure": "Tenure (mo)",
            "contract": "Contract",
            "internet_service": "Internet",
            "payment_method": "Payment method",
            "monthly_charges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
            "total_charges": st.column_config.NumberColumn("Total ($)", format="$%.2f"),
            "probability": st.column_config.ProgressColumn(
                "Churn probability", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "risk_status": "Risk band",
            "churn_label": "Observed churn",
        },
    )

    c_prev, c_info, c_next, c_export = st.columns([1, 2, 1, 2], vertical_alignment="center")
    max_page = max(1, (total + page_size - 1) // page_size)
    with c_prev:
        if st.button("Previous", disabled=page <= 1, width="stretch"):
            st.session_state["cust_page"] = page - 1
            st.rerun()
    with c_info:
        st.caption(f"Page {page} of {max_page}")
    with c_next:
        if st.button("Next", disabled=page >= max_page, width="stretch"):
            st.session_state["cust_page"] = page + 1
            st.rerun()
    with c_export:
        st.download_button(
            "Export page CSV",
            data=records_to_csv_bytes(items),
            file_name="customers_page.csv",
            mime="text/csv",
            width="stretch",
        )

    selected_rows = event.selection.rows if event and event.selection else []
    if selected_rows:
        chosen_id = str(df.iloc[selected_rows[0]]["customer_id"])
        st.session_state["selected_customer_id"] = chosen_id
        _show_customer_drawer(chosen_id)


render()
