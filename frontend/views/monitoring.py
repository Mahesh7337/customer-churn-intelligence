import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import (
    build_confusion_matrix_chart,
    build_model_version_volume_chart,
    build_prediction_volume_trend_chart,
    build_psi_drift_bar_chart,
    build_risk_split_donut,
)
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


def _metric_cards_row(metrics: dict, prefix: str) -> None:
    """Render evaluation metric KPIs from stored model evaluation metrics."""
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(f"{prefix} PR-AUC", value=f"{metrics['pr_auc']:.4f}" if "pr_auc" in metrics else None)
    with c2:
        kpi_card(f"{prefix} ROC-AUC", value=f"{metrics['roc_auc']:.4f}" if "roc_auc" in metrics else None)
    with c3:
        kpi_card(f"{prefix} Recall", value=f"{metrics['recall']:.4f}" if "recall" in metrics else None)
    with c4:
        kpi_card(
            f"{prefix} Precision",
            value=f"{metrics['precision']:.4f}" if "precision" in metrics else None,
        )

    c5, c6, c7, _ = st.columns(4)
    with c5:
        kpi_card(f"{prefix} F1-score", value=f"{metrics['f1']:.4f}" if "f1" in metrics else None)
    with c6:
        kpi_card(
            f"{prefix} Accuracy",
            value=f"{metrics['accuracy']:.4f}" if "accuracy" in metrics else None,
        )
    with c7:
        kpi_card(
            f"{prefix} Brier Score",
            value=f"{metrics['brier_score']:.4f}" if "brier_score" in metrics else None,
        )


def render() -> None:
    """Render the Model Monitoring dashboard."""
    health = fetch_health_or_render_error("monitoring")
    if health is None:
        render_page_header(
            title="Model Monitoring",
            description="Active model metadata, saved evaluation benchmarks, prediction telemetry, data quality, and drift indicators.",
        )
        return

    dataset_loaded = bool(health.get("dataset_loaded"))
    model_version = health.get("model_version")

    render_page_header(
        title="Model Monitoring",
        description="Active model metadata, saved evaluation benchmarks, prediction telemetry, data quality, and drift indicators.",
        action_label="Model Performance",
        action_page="views/performance.py",
    )

    if not dataset_loaded and not model_version:
        render_empty_state(
            title="Monitoring awaits model & dataset",
            reason="Ingest the customer dataset and train/activate a churn model to monitor telemetry and data quality.",
            action_label="Go to Settings",
            action_page="views/settings.py",
        )
        return

    client = get_api_client()
    window_days = st.sidebar.selectbox(
        "Monitoring window (days)",
        options=[7, 30, 90, 365],
        index=1,
        key="mon_window_days",
    )

    try:
        mon = client.get_monitoring_overview(window_days=int(window_days))
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key="retry_monitoring_overview")
        return

    alerts = mon.get("alerts") or []
    for alert in alerts:
        sev = str(alert.get("severity", "info")).lower()
        msg = f"**{alert['title']}:** {alert['message']}"
        if sev == "critical":
            st.error(msg)
        elif sev == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    model_info = mon["model_info"]
    perf = mon["performance"]
    preds = mon["predictions"]
    dq = mon["data_quality"]
    drift = mon["drift"]

    tab_model, tab_preds, tab_quality = st.tabs(
        [
            "Model Metadata & Benchmarks",
            "Prediction Volume & Trends",
            "Data Quality & Drift Monitoring",
        ]
    )

    with tab_model:
        st.subheader("Active Model Information")
        if not model_info["has_active_model"]:
            render_empty_state(
                title="No active model registered",
                reason=model_info["status_message"],
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                kpi_card(
                    "Active model",
                    value=model_info["name"],
                    note=f"Algorithm: {model_info['algorithm']}",
                )
            with m2:
                kpi_card(
                    "Model version",
                    value=model_info["version"],
                    note=f"Threshold: {float(model_info['threshold']):.2f}",
                )
            with m3:
                trained_str = str(model_info.get("trained_at") or "")[:10] or "Unknown"
                kpi_card(
                    "Model training date",
                    value=trained_str,
                    note=f"Calibration: {model_info.get('calibration_method') or 'N/A'}",
                )
            with m4:
                kpi_card(
                    "Artifact status",
                    value=model_info["status"].replace("_", " ").title(),
                    note=f"Train {model_info['train_rows']:,} / Test {model_info['test_rows']:,} rows",
                )

            meta_rows = [
                {"Attribute": "Model Name", "Value": model_info["name"]},
                {"Attribute": "Model Version", "Value": model_info["version"]},
                {"Attribute": "Algorithm", "Value": model_info["algorithm"]},
                {"Attribute": "Training Date (UTC)", "Value": str(model_info.get("trained_at") or "N/A")[:19]},
                {"Attribute": "Training Rows / Held-out Test Rows", "Value": f"{model_info['train_rows']:,} / {model_info['test_rows']:,} ({model_info['cv_folds']}-fold CV)"},
                {"Attribute": "Training Dataset SHA-256", "Value": str(model_info.get("training_dataset_sha256") or "N/A")},
                {"Attribute": "Artifact Integrity", "Value": model_info["status_message"]},
            ]
            st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)

            st.divider()
            st.subheader("Saved Model Evaluation Metrics")
            st.caption(
                "Note: Evaluation metrics below are read from frozen cross-validation, out-of-fold validation, and held-out test artifacts. "
                "They are never calculated from live prediction logs."
            )
            if not perf["available"]:
                render_empty_state(
                    title="Evaluation metrics unavailable",
                    reason="No saved evaluation artifacts were found for the active model.",
                )
            else:
                eval_scope = st.radio(
                    "Evaluation dataset split",
                    options=[
                        "Held-out Test Set",
                        "Out-of-Fold Validation",
                        "Training Cross-Validation",
                    ],
                    horizontal=True,
                    key="mon_eval_split",
                )
                if eval_scope == "Held-out Test Set":
                    test_m = perf["test_metrics"]
                    _metric_cards_row(test_m, "Test")
                    cm = test_m.get("confusion_matrix")
                    cls_rep = test_m.get("classification_report")
                    c_cm, c_rep = st.columns(2)
                    with c_cm:
                        if cm:
                            render_chart_card(
                                key="mon_test_cm",
                                title="Held-out test confusion matrix",
                                subtitle="Actual vs predicted classes on frozen test split.",
                                fig=build_confusion_matrix_chart(cm),
                                source="Frozen test split",
                                row_count=model_info["test_rows"],
                            )
                    with c_rep:
                        if cls_rep:
                            st.markdown("**Held-out Test Classification Report**")
                            rep_rows = [
                                {"Class / Avg": key, **val}
                                for key, val in cls_rep.items()
                                if isinstance(val, dict)
                            ]
                            st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)
                elif eval_scope == "Out-of-Fold Validation":
                    _metric_cards_row(perf["oof_metrics"], "OOF Validation")
                else:
                    cv = perf["cv_metrics"]
                    cv_rows = [{"CV Metric": k, "Value": round(float(v), 4)} for k, v in cv.items()]
                    st.dataframe(pd.DataFrame(cv_rows), width="stretch", hide_index=True)

    with tab_preds:
        st.subheader("Prediction Telemetry")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            kpi_card("Total predictions", value=f"{preds['total_predictions']:,}")
        with p2:
            kpi_card(
                "Live predictions (single/batch)",
                value=f"{preds['live_predictions_count']:,}",
                note=f"Baseline scored: {preds['baseline_predictions_count']:,}",
            )
        with p3:
            avg_p = preds.get("avg_probability")
            kpi_card(
                "Average churn probability",
                value=f"{float(avg_p) * 100:.2f}%" if avg_p is not None else None,
            )
        with p4:
            hi = next(
                (r["count"] for r in preds.get("risk_distribution", []) if r["risk_band"] == "High"),
                0,
            )
            kpi_card("High-risk predictions", value=f"{hi:,}")

        if preds["total_predictions"] == 0:
            render_empty_state(
                title="No prediction telemetry yet",
                reason="Run single, batch, or baseline predictions to track prediction volumes and risk trends.",
            )
        else:
            c1, c2 = st.columns(2)
            with c1:
                render_chart_card(
                    key="mon_pred_trend",
                    title="Predictions & high-risk trend over time",
                    subtitle="Daily prediction volume overlaid with High-Risk counts.",
                    fig=build_prediction_volume_trend_chart(preds["daily_trend"]),
                    source="predictions table",
                    row_count=preds["total_predictions"],
                )
            with c2:
                render_chart_card(
                    key="mon_risk_dist",
                    title="Churn-risk distribution",
                    subtitle="Risk tier distribution across all stored predictions.",
                    fig=build_risk_split_donut(preds["risk_distribution"]),
                    source="predictions table",
                    row_count=preds["total_predictions"],
                )

            render_chart_card(
                key="mon_vol_version",
                title="Prediction volume by model version",
                subtitle="Logged prediction counts grouped by serving model version.",
                fig=build_model_version_volume_chart(preds["volume_by_model_version"]),
                source="predictions + model_versions",
                row_count=preds["total_predictions"],
            )

    with tab_quality:
        st.subheader("Data Quality Monitoring")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            kpi_card("Total customer records", value=f"{dq['total_customers']:,}")
        with d2:
            kpi_card("Missing values", value=f"{dq['missing_values_total']:,}")
        with d3:
            kpi_card(
                "Duplicate / invalid rows",
                value=f"{dq['duplicate_customer_ids'] + dq['batch_rejected_rows']:,}",
                note=f"Duplicates: {dq['duplicate_customer_ids']:,} · Batch rejected: {dq['batch_rejected_rows']:,}",
            )
        with d4:
            kpi_card("Validation status", value=dq["validation_status"])

        if dq.get("missing_by_column"):
            st.dataframe(
                pd.DataFrame(
                    [{"Column": col, "Missing Count": cnt} for col, cnt in dq["missing_by_column"].items()]
                ),
                width="stretch",
                hide_index=True,
            )

        st.divider()
        st.subheader("Data & Prediction Drift Indicators (PSI)")
        b1, b2 = st.columns([3, 1])
        with b1:
            st.caption(
                "Drift monitoring compares live predictions (`single` and `batch` sources within the selected window) "
                "against the active model's training `baseline_stats.json`."
            )
        with b2:
            if st.button("Save Snapshot", type="primary", width="stretch", key="mon_save_snap_btn"):
                try:
                    client.run_monitoring_snapshot(window_days=int(window_days))
                    st.toast("Monitoring snapshot saved.")
                    st.rerun()
                except APIError as exc:
                    render_api_error(exc.message, exc.detail, retry_key="retry_mon_snapshot")

        if not drift["available"]:
            st.info(str(drift.get("reason") or "Drift monitoring is not yet available."))
        else:
            dr1, dr2, dr3 = st.columns(3)
            with dr1:
                kpi_card("Live sample in window", value=f"{drift['sample_size']:,}")
            with dr2:
                kpi_card(
                    "Prediction score PSI",
                    value=f"{drift['score_psi']:.4f}" if drift.get("score_psi") is not None else None,
                    note=f"Status: {drift.get('score_status') or 'N/A'}",
                )
            with dr3:
                kpi_card(
                    "Features above Watch PSI",
                    value=f"{drift['features_drifting']:,}",
                    note=f"Overall: {drift['overall_status'].title()}",
                )

            render_chart_card(
                key="mon_psi_features",
                title="Feature Population Stability Index (PSI)",
                subtitle="Compares live prediction inputs against training baseline proportions.",
                fig=build_psi_drift_bar_chart(drift["feature_drift"]),
                source="baseline_stats.json vs live predictions",
                row_count=drift["sample_size"],
            )
            st.dataframe(pd.DataFrame(drift["feature_drift"]), width="stretch", hide_index=True)

            if drift.get("score_comparison"):
                st.markdown("**Prediction Probability Distribution Comparison (Baseline vs Live)**")
                st.dataframe(pd.DataFrame(drift["score_comparison"]), width="stretch", hide_index=True)

        reports = mon.get("reports") or []
        if reports:
            st.subheader("Stored Monitoring Snapshots")
            rep_rows = [
                {
                    "Run Date (UTC)": str(r["created_at"]).replace("T", " ")[:19],
                    "Status": r["status"],
                    "Live Sample Size": r["sample_size"],
                    "Score PSI": r["metrics"].get("score_psi"),
                    "Features Drifting": r["metrics"].get("features_drifting"),
                }
                for r in reports
            ]
            st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)


render()
