import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import build_probability_gauge
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.badges import render_risk_badge
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.export import records_to_csv_bytes
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card

YES_NO = ["Yes", "No"]
MULTI_LINE_OPTS = ["No", "Yes", "No phone service"]
INTERNET_OPTS = ["DSL", "Fiber optic", "No"]
ADDON_OPTS = ["No", "Yes", "No internet service"]
CONTRACT_OPTS = ["Month-to-month", "One year", "Two year"]
PAYMENT_OPTS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


def _default_form_values() -> dict:
    return {
        "customer_id": "",
        "tenure": 12,
        "contract": "Month-to-month",
        "partner": "No",
        "dependents": "No",
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "No",
        "streaming_movies": "No",
        "paperless_billing": "Yes",
        "payment_method": "Electronic check",
        "monthly_charges": 70.0,
        "total_charges": 840.0,
    }


def _opt_index(options: list[str], value: object) -> int:
    text = str(value)
    return options.index(text) if text in options else 0


def render() -> None:
    """Render the Churn Prediction page backed by /api/v1/predictions."""
    health = fetch_health_or_render_error("predict")
    model_version = health.get("model_version") if health else None
    model_ready = health.get("model") == "ready" if health else False
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    render_page_header(
        title="Churn Prediction",
        description="Score a single customer or upload a CSV batch and persist every prediction.",
        data_as_of="Ingested" if dataset_loaded else None,
        model_version=model_version,
        action_label="Model Performance",
        action_page="views/performance.py",
    )

    if not model_ready:
        render_empty_state(
            title="Prediction disabled until a model is active",
            reason="Train and activate a model version first (`python -m ml.train`).",
            action_label="Model Performance",
            action_page="views/performance.py",
        )
        return

    if "predict_form_defaults" not in st.session_state:
        st.session_state["predict_form_defaults"] = _default_form_values()

    single_tab, batch_tab = st.tabs(["Single customer", "Batch upload"])

    with single_tab:
        # Optional load-by-ID control
        c_load_id, c_load_btn, c_clear_btn, _ = st.columns(
            [2, 1, 1, 2], vertical_alignment="bottom"
        )
        preset_id = st.session_state.get("selected_customer_id") or ""
        with c_load_id:
            lookup_id = st.text_input(
                "Load existing customer by ID (optional)",
                value=preset_id,
                placeholder="e.g. 7590-VHVEG",
                key="pred_lookup_id",
            )
        with c_load_btn:
            if st.button("Load by ID", width="stretch", key="btn_load_cust"):
                if lookup_id.strip():
                    try:
                        cust = get_api_client().get_customer(lookup_id.strip())
                        st.session_state["predict_form_defaults"] = {
                            "customer_id": cust["customer_id"],
                            "tenure": int(cust["tenure"]),
                            "contract": cust["contract"],
                            "partner": cust["partner"],
                            "dependents": cust["dependents"],
                            "phone_service": cust["phone_service"],
                            "multiple_lines": cust["multiple_lines"],
                            "internet_service": cust["internet_service"],
                            "online_security": cust["online_security"],
                            "online_backup": cust["online_backup"],
                            "device_protection": cust["device_protection"],
                            "tech_support": cust["tech_support"],
                            "streaming_tv": cust["streaming_tv"],
                            "streaming_movies": cust["streaming_movies"],
                            "paperless_billing": cust["paperless_billing"],
                            "payment_method": cust["payment_method"],
                            "monthly_charges": float(cust["monthly_charges"]),
                            "total_charges": float(cust["total_charges"] or 0.0),
                        }
                        st.session_state["last_single_prediction"] = None
                        st.success(f"Loaded customer {cust['customer_id']} into form.")
                    except APIError as exc:
                        render_api_error(exc.message, exc.detail, retry_key="retry_load_cust")
        with c_clear_btn:
            if st.button("Reset (Ad-hoc)", width="stretch", key="btn_reset_adhoc"):
                st.session_state["predict_form_defaults"] = _default_form_values()
                st.session_state["selected_customer_id"] = None
                st.session_state["last_single_prediction"] = None
                st.rerun()

        defaults = st.session_state["predict_form_defaults"]
        col_form, col_result = st.columns([7, 5])

        with col_form:
            with st.form("single_prediction_form"):
                st.subheader("Customer Inputs")
                t_acc, t_srv, t_bill = st.tabs(["Account", "Services", "Billing"])

                with t_acc:
                    a1, a2 = st.columns(2)
                    with a1:
                        tenure = st.number_input(
                            "Tenure (months)", min_value=0, max_value=120, value=int(defaults["tenure"])
                        )
                        contract = st.selectbox(
                            "Contract", CONTRACT_OPTS, index=_opt_index(CONTRACT_OPTS, defaults["contract"])
                        )
                    with a2:
                        partner = st.selectbox(
                            "Partner", YES_NO, index=_opt_index(YES_NO, defaults["partner"])
                        )
                        dependents = st.selectbox(
                            "Dependents", YES_NO, index=_opt_index(YES_NO, defaults["dependents"])
                        )

                with t_srv:
                    s1, s2 = st.columns(2)
                    with s1:
                        phone_service = st.selectbox(
                            "Phone service",
                            YES_NO,
                            index=_opt_index(YES_NO, defaults["phone_service"]),
                        )
                        multiple_lines = st.selectbox(
                            "Multiple lines",
                            MULTI_LINE_OPTS,
                            index=_opt_index(MULTI_LINE_OPTS, defaults["multiple_lines"]),
                        )
                        internet_service = st.selectbox(
                            "Internet service",
                            INTERNET_OPTS,
                            index=_opt_index(INTERNET_OPTS, defaults["internet_service"]),
                        )
                        online_security = st.selectbox(
                            "Online security",
                            ADDON_OPTS,
                            index=_opt_index(ADDON_OPTS, defaults["online_security"]),
                        )
                    with s2:
                        online_backup = st.selectbox(
                            "Online backup",
                            ADDON_OPTS,
                            index=_opt_index(ADDON_OPTS, defaults["online_backup"]),
                        )
                        device_protection = st.selectbox(
                            "Device protection",
                            ADDON_OPTS,
                            index=_opt_index(ADDON_OPTS, defaults["device_protection"]),
                        )
                        tech_support = st.selectbox(
                            "Tech support",
                            ADDON_OPTS,
                            index=_opt_index(ADDON_OPTS, defaults["tech_support"]),
                        )
                        streaming_tv = st.selectbox(
                            "Streaming TV",
                            ADDON_OPTS,
                            index=_opt_index(ADDON_OPTS, defaults["streaming_tv"]),
                        )
                        streaming_movies = st.selectbox(
                            "Streaming movies",
                            ADDON_OPTS,
                            index=_opt_index(ADDON_OPTS, defaults["streaming_movies"]),
                        )

                with t_bill:
                    b1, b2 = st.columns(2)
                    with b1:
                        paperless_billing = st.selectbox(
                            "Paperless billing",
                            YES_NO,
                            index=_opt_index(YES_NO, defaults["paperless_billing"]),
                        )
                        payment_method = st.selectbox(
                            "Payment method",
                            PAYMENT_OPTS,
                            index=_opt_index(PAYMENT_OPTS, defaults["payment_method"]),
                        )
                    with b2:
                        monthly_charges = st.number_input(
                            "Monthly charges ($)",
                            min_value=0.0,
                            value=float(defaults["monthly_charges"]),
                            step=1.0,
                        )
                        total_charges = st.number_input(
                            "Total charges ($)",
                            min_value=0.0,
                            value=float(defaults["total_charges"]),
                            step=10.0,
                        )

                submitted = st.form_submit_button("Predict churn", type="primary", width="stretch")

            if submitted:
                payload = {
                    "tenure": int(tenure),
                    "phone_service": phone_service,
                    "multiple_lines": multiple_lines,
                    "internet_service": internet_service,
                    "online_security": online_security,
                    "online_backup": online_backup,
                    "device_protection": device_protection,
                    "tech_support": tech_support,
                    "streaming_tv": streaming_tv,
                    "streaming_movies": streaming_movies,
                    "partner": partner,
                    "dependents": dependents,
                    "contract": contract,
                    "paperless_billing": paperless_billing,
                    "payment_method": payment_method,
                    "monthly_charges": float(monthly_charges),
                    "total_charges": float(total_charges),
                }
                if defaults.get("customer_id"):
                    payload["customer_id"] = defaults["customer_id"]
                try:
                    st.session_state["last_single_prediction"] = get_api_client().predict_single(
                        payload
                    )
                except APIError as exc:
                    render_api_error(exc.message, exc.detail, retry_key="retry_single_pred")

        with col_result:
            result = st.session_state.get("last_single_prediction")
            if not result:
                kpi_card(
                    "Predicted churn probability",
                    value=None,
                    missing="Enter details and run a prediction",
                )
                kpi_card(
                    "Assigned risk band",
                    value=None,
                    missing="Enter details and run a prediction",
                )
            else:
                prob = float(result["probability"])
                band = str(result["risk_band"])
                thresh = float(result["threshold"])

                r1, r2 = st.columns(2)
                with r1:
                    kpi_card(
                        "Churn probability",
                        value=f"{prob * 100:.2f}%",
                        note=f"Threshold: {thresh * 100:.1f}%",
                    )
                with r2:
                    kpi_card(
                        "Predicted churn",
                        value="Yes" if result["predicted_churn"] else "No",
                        note=f"Risk classification: {band.title()}",
                    )

                st.markdown("**Risk Classification:**")
                render_risk_badge(band)
                render_chart_card(
                    key="pred_gauge",
                    title="Churn Probability Gauge",
                    subtitle="Calibrated probability relative to operating threshold",
                    fig=build_probability_gauge(prob, thresh, band),
                    source="Calibrated Churn Model",
                    row_count=1,
                )
                st.caption(f"Prediction ID: `{result['prediction_id']}`")
                if result.get("customer_id"):
                    if st.button("Explain in SHAP", width="stretch", key="btn_goto_shap"):
                        st.session_state["selected_customer_id"] = result["customer_id"]
                        st.switch_page("views/shap.py")

    with batch_tab:
        uploaded = st.file_uploader(
            "Upload Telco CSV file (max 5 MB, 10,000 rows)",
            type=["csv"],
            key="batch_csv_uploader",
        )
        if uploaded is not None:
            if st.button("Score batch CSV", type="primary", key="btn_score_batch"):
                try:
                    batch_resp = get_api_client().predict_batch(
                        uploaded.name, uploaded.getvalue()
                    )
                    st.session_state["last_batch_prediction"] = batch_resp
                except APIError as exc:
                    render_api_error(exc.message, exc.detail, retry_key="retry_batch_pred")

        batch_resp = st.session_state.get("last_batch_prediction")
        if not batch_resp:
            render_empty_state(
                title="No batch scored yet",
                reason="Upload a valid CSV file and click 'Score batch CSV' to run batch predictions.",
            )
        else:
            b1, b2, b3 = st.columns(3)
            with b1:
                kpi_card("Total rows", value=f"{batch_resp['total_rows']:,}", note=batch_resp["filename"])
            with b2:
                kpi_card("Scored rows", value=f"{batch_resp['scored_rows']:,}", note="Valid records scored")
            with b3:
                kpi_card("Rejected rows", value=f"{batch_resp['rejected_rows']:,}", note="Validation failures")

            if batch_resp["results"]:
                res_df = pd.DataFrame(batch_resp["results"])
                st.dataframe(
                    res_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "customer_id": "Customer ID",
                        "probability": st.column_config.ProgressColumn(
                            "Churn probability", min_value=0.0, max_value=1.0, format="%.2f"
                        ),
                        "predicted_churn": "Predicted churn",
                        "risk_band": "Risk band",
                        "prediction_id": "Prediction ID",
                    },
                )
                st.download_button(
                    "Download scored results CSV",
                    data=records_to_csv_bytes(batch_resp["results"]),
                    file_name=f"scored_{batch_resp['filename']}",
                    mime="text/csv",
                )

            if batch_resp["errors"]:
                with st.expander(f"Rejected rows ({len(batch_resp['errors'])})"):
                    st.dataframe(
                        pd.DataFrame(batch_resp["errors"]),
                        width="stretch",
                        hide_index=True,
                    )


render()
