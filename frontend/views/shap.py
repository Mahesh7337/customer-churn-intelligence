import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import (
    build_shap_beeswarm_chart,
    build_shap_dependence_chart,
    build_shap_importance_bar,
    build_shap_waterfall_chart,
)
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.badges import render_risk_badge
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


def render() -> None:
    """Render the SHAP Explainability page with Global and Individual tabs."""
    health = fetch_health_or_render_error("shap")
    model_version = health.get("model_version") if health else None
    model_ready = health.get("model") == "ready" if health else False
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    render_page_header(
        title="SHAP Explainability",
        description="Global feature attributions and individual customer risk explanations.",
        data_as_of="Ingested" if dataset_loaded else None,
        model_version=model_version,
        action_label="Churn Prediction",
        action_page="views/predict.py",
    )

    if health is None:
        return

    st.info("These describe the model's behaviour, not proven causes of churn.")

    if not model_ready or not dataset_loaded:
        render_empty_state(
            title="SHAP explanations unavailable",
            reason="Ingest the customer dataset and activate a trained model before inspecting SHAP explanations.",
            action_label="Model Performance",
            action_page="views/performance.py",
        )
        return

    default_mode_idx = 1 if st.session_state.get("selected_customer_id") else 0
    shap_mode = st.radio(
        "Explainability scope",
        options=["Global Explainability", "Individual Customer"],
        index=default_mode_idx,
        horizontal=True,
        label_visibility="collapsed",
        key="shap_view_mode",
    )

    if shap_mode == "Global Explainability":
        try:
            with st.spinner("Loading global SHAP attributions..."):
                global_data = get_api_client().get_global_shap(model_version=model_version)
        except APIError as exc:
            render_api_error(exc.message, exc.detail, retry_key="retry_shap_global")
            global_data = None

        if global_data:
            output_space = global_data["output_space"]
            sample_size = global_data["sample_size"]
            importance = global_data["importance"]

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card("Explainer", value=global_data["explainer_type"], note=f"Algorithm: {global_data['algorithm']}")
            with k2:
                kpi_card("Output space", value=output_space, note="Pre-calibration model")
            with k3:
                kpi_card("Base value", value=f"{global_data['base_value']:.4f}", note="Expected background score")
            with k4:
                kpi_card("Test sample size", value=f"{sample_size:,}", note="Held-out customer rows")

            st.caption(
                f"Explanations come from the pre-calibration {global_data['algorithm']} model in {output_space} space. "
                "Probability calibration rescales raw outputs afterwards, so contributions explain the raw model score rather than summing directly to the calibrated probability."
            )

            c1, c2 = st.columns(2)
            with c1:
                render_chart_card(
                    key="shap_global_bar",
                    title="Global feature importance",
                    subtitle="Top features ranked by mean absolute SHAP contribution",
                    fig=build_shap_importance_bar(importance, output_space=output_space),
                    source=f"{global_data['explainer_type']} (SHAP)",
                    row_count=sample_size,
                )
            with c2:
                render_chart_card(
                    key="shap_beeswarm",
                    title="SHAP summary beeswarm",
                    subtitle="Direction and magnitude across feature values (blue = low, red = high)",
                    fig=build_shap_beeswarm_chart(
                        global_data["beeswarm_points"],
                        importance,
                        output_space=output_space,
                    ),
                    source=f"{global_data['explainer_type']} (SHAP)",
                    row_count=sample_size,
                )

            dep_dict = global_data.get("dependence", {})
            if dep_dict:
                dep_options = {dep_dict[k]["label"]: k for k in dep_dict.keys()}
                chosen_dep_label = st.selectbox(
                    "Feature dependence selector",
                    list(dep_options.keys()),
                    key="shap_dep_feature",
                )
                chosen_key = dep_options[chosen_dep_label]
                render_chart_card(
                    key="shap_dependence",
                    title=f"Feature dependence: {chosen_dep_label}",
                    subtitle="How feature values relate to SHAP impact across held-out customers",
                    fig=build_shap_dependence_chart(dep_dict[chosen_key], output_space=output_space),
                    source=f"{global_data['explainer_type']} (SHAP)",
                    row_count=sample_size,
                )

            st.subheader("Feature Impact Analysis")
            impact_df = pd.DataFrame(importance)[
                ["label", "mean_abs_shap", "mean_shap", "mean_positive_impact", "mean_negative_impact", "std_shap"]
            ].rename(
                columns={
                    "label": "Feature",
                    "mean_abs_shap": "Mean |SHAP|",
                    "mean_shap": "Mean SHAP",
                    "mean_positive_impact": "Avg Risk-Increasing",
                    "mean_negative_impact": "Avg Risk-Decreasing",
                    "std_shap": "Std Dev",
                }
            )
            st.dataframe(impact_df, width="stretch", hide_index=True)

    elif shap_mode == "Individual Customer":
        try:
            cust_page = get_api_client().get_customers(page=1, page_size=50, sort="customer_id")
            sample_ids = [item["customer_id"] for item in cust_page.get("items", [])]
        except APIError:
            sample_ids = []

        default_cid = st.session_state.get("selected_customer_id") or (
            sample_ids[0] if sample_ids else ""
        )

        c_id, c_pick, c_btn = st.columns([2, 2, 1], vertical_alignment="bottom")
        with c_id:
            typed_cid = st.text_input(
                "Customer ID",
                value=default_cid,
                placeholder="e.g. 7590-VHVEG",
                key="shap_customer_input",
            )
        with c_pick:
            if sample_ids:
                picked = st.selectbox(
                    "Or pick from customer register",
                    sample_ids,
                    index=sample_ids.index(default_cid) if default_cid in sample_ids else 0,
                    key="shap_customer_select",
                )
            else:
                picked = ""
        with c_btn:
            explain_clicked = st.button("Explain", type="primary", width="stretch", key="btn_explain_cust")

        target_cid = (typed_cid or picked).strip()
        if explain_clicked and picked and not typed_cid.strip():
            target_cid = picked
        if target_cid:
            st.session_state["selected_customer_id"] = target_cid

        if not target_cid:
            render_empty_state(
                title="Select a customer to explain",
                reason="Enter or select a valid Customer ID above to view local SHAP contributions.",
            )
            return

        try:
            with st.spinner("Computing customer SHAP explanation..."):
                local_data = get_api_client().get_customer_shap(target_cid)
        except APIError as exc:
            render_api_error(exc.message, exc.detail, retry_key="retry_shap_local")
            return

        prob = float(local_data["probability"])
        thresh = float(local_data["threshold"])
        band = str(local_data["risk_band"])
        out_space = str(local_data["output_space"])

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card(
                "Customer ID",
                value=local_data["customer_id"],
                note=f"Outcome: {'Churn' if local_data['predicted_churn'] else 'Retain'}",
            )
        with m2:
            kpi_card(
                "Calibrated churn probability",
                value=f"{prob * 100:.2f}%",
                note=f"Threshold: {thresh * 100:.1f}% · Predicted: {'Yes' if local_data['predicted_churn'] else 'No'}",
            )
        with m3:
            kpi_card(
                "Base value (pre-calibration)",
                value=f"{local_data['base_value']:.4f}",
                note=f"Space: {out_space} · Cached: {'Yes' if local_data['cached'] else 'No'}",
            )
        with m4:
            st.markdown("**Assigned Risk Category**")
            render_risk_badge(band)
            st.caption(f"Explainer: {local_data['explainer_type']}")

        st.caption(
            f"Note: Contributions below explain the pre-calibration model score in {out_space} space; "
            f"calibration maps that raw score to the displayed {prob * 100:.2f}% probability."
        )

        col_inc, col_dec = st.columns(2)
        with col_inc:
            st.subheader("Top Factors Increasing Churn Risk")
            inc = local_data.get("top_increasing", [])
            if inc:
                for item in inc:
                    st.markdown(f"- **{item['label']}** (`{item['value']}`): `{item['shap_value']:+.4f}` — {item['sentence']}")
            else:
                st.caption("No positive risk-increasing factors found.")

        with col_dec:
            st.subheader("Top Factors Decreasing Churn Risk")
            dec = local_data.get("top_decreasing", [])
            if dec:
                for item in dec:
                    st.markdown(f"- **{item['label']}** (`{item['value']}`): `{item['shap_value']:+.4f}` — {item['sentence']}")
            else:
                st.caption("No negative risk-decreasing factors found.")

        render_chart_card(
            key="shap_waterfall",
            title=f"SHAP Waterfall — {local_data['customer_id']}",
            subtitle=f"Pre-calibration feature contributions in {out_space} space",
            fig=build_shap_waterfall_chart(
                base_value=local_data["base_value"],
                contributions=local_data["contributions"],
                output_space=out_space,
            ),
            source=f"{local_data['explainer_type']} (prediction {str(local_data['prediction_id'])[:8]}...)",
            row_count=len(local_data["contributions"]),
        )

        with st.expander("Full Grouped Feature Contributions Table"):
            contrib_df = pd.DataFrame(local_data["contributions"])[
                ["label", "value", "shap_value", "direction", "sentence"]
            ].rename(
                columns={
                    "label": "Feature",
                    "value": "Customer Value",
                    "shap_value": f"SHAP ({out_space})",
                    "direction": "Direction",
                    "sentence": "Plain-language Explanation",
                }
            )
            st.dataframe(contrib_df, width="stretch", hide_index=True)


render()
