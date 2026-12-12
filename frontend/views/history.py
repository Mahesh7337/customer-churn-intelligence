import datetime as dt

import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import (
    build_prediction_volume_trend_chart,
    build_probability_histogram_chart,
    build_risk_split_donut,
)
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.badges import render_risk_badge
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.export import records_to_csv_bytes
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


def _render_prediction_details(client, prediction_id: str) -> None:
    """Fetch and render customer info, SHAP summary, and retention actions for a prediction."""
    try:
        detail = client.get_prediction_detail(prediction_id)
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key=f"retry_pred_detail_{prediction_id}")
        return

    with st.container(border=True):
        st.subheader(
            f"Prediction Detail — {detail.get('customer_id') or 'Ad-hoc Customer'}"
        )
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            kpi_card(
                "Churn probability",
                value=f"{float(detail['probability']) * 100:.2f}%",
                note=f"Threshold: {float(detail['threshold']) * 100:.1f}%",
            )
        with d2:
            kpi_card(
                "Predicted result",
                value="Churn (Yes)" if detail["predicted_churn"] else "Retain (No)",
                note=f"Source: {detail['source']}",
            )
        with d3:
            st.markdown("**Risk Category**")
            render_risk_badge(detail["risk_band"])
            st.caption(f"Model: {detail['model_name']} (`{detail['model_version']}`)")
        with d4:
            ts = str(detail["created_at"]).replace("T", " ")[:19]
            kpi_card(
                "Prediction timestamp",
                value=ts[:10],
                note=f"Time (UTC): {ts[11:]}",
            )

        info = detail.get("customer_info") or {}
        if info:
            st.markdown("**Customer Record Snapshot**")
            c_rows = [{"Field": k, "Value": str(v)} for k, v in info.items()]
            st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)

        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown("**SHAP Explanation**")
            shap_exp = detail.get("shap_explanation")
            if shap_exp:
                inc = shap_exp.get("top_increasing") or []
                dec = shap_exp.get("top_decreasing") or []
                for item in inc[:3]:
                    st.markdown(
                        f"- **Increases risk:** {item.get('label', item.get('feature'))} "
                        f"(`{float(item.get('shap_value', 0)):+.4f}`)"
                    )
                for item in dec[:3]:
                    st.markdown(
                        f"- **Decreases risk:** {item.get('label', item.get('feature'))} "
                        f"(`{float(item.get('shap_value', 0)):+.4f}`)"
                    )
            else:
                st.caption("No cached SHAP explanation is stored for this prediction yet.")

        with right_col:
            st.markdown("**Retention Recommendations**")
            recs = detail.get("recommendations") or []
            if recs:
                for rec in recs:
                    st.markdown(
                        f"- **{rec['rule_code']} · {rec['action']}** (`{rec['channel']}`, status: `{rec['status']}`)\n"
                        f"  _{rec['reason']}_"
                    )
            else:
                st.caption("No retention recommendations stored for this prediction.")


def render() -> None:
    """Render the Prediction History audit interface."""
    health = fetch_health_or_render_error("history")
    if health is None:
        render_page_header(
            title="Prediction History",
            description="Audit trail of scored churn predictions, filterable outcomes, and explanations.",
        )
        return

    dataset_loaded = bool(health.get("dataset_loaded"))
    model_version = health.get("model_version")

    render_page_header(
        title="Prediction History",
        description="Audit trail of scored churn predictions, filterable outcomes, and explanations.",
        action_label="Predict Churn",
        action_page="views/predict.py",
    )

    if not dataset_loaded and not model_version:
        render_empty_state(
            title="No predictions logged yet",
            reason="Ingest a dataset and score customers to inspect prediction history.",
            action_label="Go to Settings",
            action_page="views/settings.py",
        )
        return

    client = get_api_client()

    with st.sidebar:
        st.divider()
        st.subheader("History Filters")
        search_customer = st.text_input(
            "Customer ID",
            placeholder="e.g. 7590-VHVEG",
            key="hist_search",
        )
        risk_filter = st.selectbox(
            "Risk category",
            options=["All", "high", "medium", "low"],
            key="hist_risk",
        )
        outcome_filter = st.selectbox(
            "Predicted result",
            options=["All", "Churn (Yes)", "Retain (No)"],
            key="hist_outcome",
        )
        source_filter_label = st.selectbox(
            "Prediction source",
            options=["All", "Live (Single & Batch)", "single", "batch", "baseline"],
            key="hist_source",
        )
        use_dates = st.checkbox("Filter by date range", value=False, key="hist_use_dates")
        date_from_val = None
        date_to_val = None
        if use_dates:
            today = dt.date.today()
            d_from = st.date_input("From date", value=today - dt.timedelta(days=30), key="hist_d_from")
            d_to = st.date_input("To date", value=today, key="hist_d_to")
            date_from_val = d_from.isoformat()
            date_to_val = d_to.isoformat()

        selected_model_filter = st.session_state.get("hist_model_ver", "All")
        if st.button("Clear Filters", width="stretch", key="hist_clear_btn"):
            st.session_state["hist_search"] = ""
            st.session_state["hist_risk"] = "All"
            st.session_state["hist_outcome"] = "All"
            st.session_state["hist_source"] = "All"
            st.session_state["hist_model_ver"] = "All"
            st.session_state["hist_use_dates"] = False
            st.session_state["hist_page"] = 1
            st.rerun()

    predicted_bool = (
        True
        if outcome_filter == "Churn (Yes)"
        else (False if outcome_filter == "Retain (No)" else None)
    )
    source_param = (
        "live"
        if source_filter_label == "Live (Single & Batch)"
        else (None if source_filter_label == "All" else source_filter_label)
    )
    page = int(st.session_state.get("hist_page", 1))

    try:
        history = client.get_prediction_history(
            date_from=date_from_val,
            date_to=date_to_val,
            risk_band=risk_filter,
            predicted_churn=predicted_bool,
            model_version=selected_model_filter,
            source=source_param,
            search=search_customer,
            page=page,
            page_size=25,
        )
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key="retry_prediction_history")
        return

    with st.sidebar:
        version_options = ["All"] + list(history.get("available_model_versions", []))
        current_idx = (
            version_options.index(selected_model_filter)
            if selected_model_filter in version_options
            else 0
        )
        chosen_ver = st.selectbox(
            "Model version",
            options=version_options,
            index=current_idx,
            key="hist_model_sel_widget",
        )
        if chosen_ver != selected_model_filter:
            st.session_state["hist_model_ver"] = chosen_ver
            st.session_state["hist_page"] = 1
            st.rerun()

    summary = history["summary"]
    total_preds = int(summary["total_predictions"])

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        kpi_card("Total predictions", value=f"{total_preds:,}")
    with k2:
        kpi_card("High-risk predictions", value=f"{summary['high_risk_predictions']:,}")
    with k3:
        kpi_card("Medium-risk predictions", value=f"{summary['medium_risk_predictions']:,}")
    with k4:
        kpi_card("Low-risk predictions", value=f"{summary['low_risk_predictions']:,}")
    with k5:
        avg_p = summary.get("avg_probability")
        kpi_card(
            "Avg churn probability",
            value=f"{float(avg_p) * 100:.2f}%" if avg_p is not None else None,
            missing="scored predictions",
        )

    if total_preds == 0:
        render_empty_state(
            title="No matching prediction records",
            reason="Run single/batch predictions or clear active filters to inspect stored predictions.",
        )
        return

    c1, c2 = st.columns(2)
    with c1:
        render_chart_card(
            key="history_volume",
            title="Prediction volume over time",
            subtitle="Daily prediction count and high-risk volume across matching records.",
            fig=build_prediction_volume_trend_chart(history["volume_over_time"]),
            source="predictions table",
            row_count=total_preds,
        )
    with c2:
        render_chart_card(
            key="history_risk_split",
            title="Risk category distribution",
            subtitle="Share of matching predictions across High, Medium, and Low risk tiers.",
            fig=build_risk_split_donut(history["risk_distribution"]),
            source="predictions table",
            row_count=total_preds,
        )

    render_chart_card(
        key="history_prob_hist",
        title="Churn probability distribution",
        subtitle="Calibrated probability histogram across matching prediction records.",
        fig=build_probability_histogram_chart(history["probability_histogram"]),
        source="predictions table",
        row_count=total_preds,
    )

    items = history["items"]
    table_df = pd.DataFrame(
        [
            {
                "Prediction ID": str(row["prediction_id"]),
                "Customer ID": row.get("customer_id") or "Ad-hoc",
                "Source": str(row.get("source", "single")).title(),
                "Prediction Date and Time": str(row["created_at"]).replace("T", " ")[:19],
                "Churn Probability (%)": round(float(row["probability"]) * 100.0, 2),
                "Risk Category": row["risk_label"],
                "Predicted Result": "Yes" if row["predicted_churn"] else "No",
                "Model Version": row["model_version"],
            }
            for row in items
        ]
    )

    st.subheader(f"Prediction Records (Page {history['page']} of {history['total_pages']})")
    selection = st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"hist_table_p{history['page']}",
        column_config={
            "Churn Probability (%)": st.column_config.ProgressColumn(
                "Churn Probability", min_value=0.0, max_value=100.0, format="%.2f%%"
            ),
        },
    )

    p1, p2, p3, p4 = st.columns([1, 2, 1, 2], vertical_alignment="center")
    with p1:
        if st.button("Previous", disabled=history["page"] <= 1, width="stretch", key="hist_prev"):
            st.session_state["hist_page"] = history["page"] - 1
            st.rerun()
    with p2:
        st.caption(f"Showing page {history['page']} of {history['total_pages']} ({total_preds:,} records)")
    with p3:
        if st.button(
            "Next",
            disabled=history["page"] >= history["total_pages"],
            width="stretch",
            key="hist_next",
        ):
            st.session_state["hist_page"] = history["page"] + 1
            st.rerun()
    with p4:
        filter_sig = (
            date_from_val,
            date_to_val,
            risk_filter,
            predicted_bool,
            selected_model_filter,
            source_param,
            search_customer,
        )
        if st.button("Prepare Filtered CSV", width="stretch", key="hist_prep_csv"):
            try:
                export_rows = client.export_prediction_history(
                    date_from=date_from_val,
                    date_to=date_to_val,
                    risk_band=risk_filter,
                    predicted_churn=predicted_bool,
                    model_version=selected_model_filter,
                    source=source_param,
                    search=search_customer,
                )
                st.session_state["hist_prepared_csv"] = (filter_sig, records_to_csv_bytes(export_rows))
            except APIError:
                st.session_state["hist_prepared_csv"] = (filter_sig, records_to_csv_bytes(items))
        prepared = st.session_state.get("hist_prepared_csv")
        if prepared and prepared[0] == filter_sig:
            st.download_button(
                "Download CSV",
                data=prepared[1],
                file_name="prediction_history.csv",
                mime="text/csv",
                width="stretch",
                key="hist_export_csv",
            )

    selected_rows = selection.selection.rows if selection and selection.selection else []
    selected_pred_id: str | None = (
        str(items[selected_rows[0]]["prediction_id"]) if selected_rows else None
    )

    if items:
        pick_options = {
            f"{r.get('customer_id') or 'Ad-hoc'} · {str(r['created_at'])[:19]} ({str(r['prediction_id'])[:8]})": str(
                r["prediction_id"]
            )
            for r in items
        }
        chosen_opt = st.selectbox(
            "Or choose a prediction to inspect full details",
            options=["— Select prediction —"] + list(pick_options.keys()),
            key="hist_detail_select",
        )
        if not selected_pred_id and chosen_opt in pick_options:
            selected_pred_id = pick_options[chosen_opt]

    if selected_pred_id:
        _render_prediction_details(client, selected_pred_id)


render()
