import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import (
    build_calibration_curve_chart,
    build_confusion_matrix_chart,
    build_pr_curve_chart,
    build_roc_curve_chart,
)
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


def render() -> None:
    """Render the Model Performance & Four-Model Comparison page."""
    health = fetch_health_or_render_error("performance")
    model_version = health.get("model_version") if health else None
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    render_page_header(
        title="Model Performance",
        description="Held-out test evaluation, CV tuning comparison, calibration, and threshold analysis.",
        data_as_of="Ingested" if dataset_loaded else None,
        model_version=model_version,
        action_label="Churn Prediction",
        action_page="views/predict.py",
    )

    if health is None:
        return

    try:
        models_payload = get_api_client().get_models()
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key="retry_models_list")
        return

    models = models_payload.get("models", [])
    if not models:
        cols = st.columns(4)
        for label, col in zip(["PR-AUC", "ROC-AUC", "Recall (Churn)", "Brier Score"], cols):
            with col:
                kpi_card(label, value=None, missing="model training (Phase 3)")
        render_empty_state(
            title="No trained models registered",
            reason="Run `python -m ml.train` to train and compare Logistic Regression, Random Forest, XGBoost, and LightGBM.",
        )
        return

    model_labels = {
        f"{m['name']} ({m['version']})" + (" — Active" if m["is_active"] else ""): m
        for m in models
    }
    label_list = list(model_labels.keys())
    default_idx = next((i for i, m in enumerate(models) if m["is_active"]), 0)

    c_sel, c_thresh = st.columns([2, 2], vertical_alignment="bottom")
    with c_sel:
        chosen_label = st.selectbox("Inspect model", label_list, index=default_idx, key="perf_model_sel")
    chosen_model = model_labels[chosen_label]
    default_thresh = float(chosen_model["threshold"])

    with c_thresh:
        preview_thresh = st.slider(
            "Threshold preview (does not overwrite operating threshold)",
            min_value=0.10,
            max_value=0.90,
            value=round(default_thresh, 2),
            step=0.01,
            key=f"perf_thresh_{chosen_model['id']}",
        )

    st.caption(
        "Operating thresholds are selected strictly on out-of-fold cross-validation predictions, never on the held-out test set."
    )

    try:
        eval_data = get_api_client().get_model_evaluation(
            str(chosen_model["id"]),
            threshold=preview_thresh if abs(preview_thresh - default_thresh) > 1e-4 else None,
        )
    except APIError as exc:
        render_api_error(exc.message, exc.detail, retry_key="retry_model_eval")
        return

    if eval_data.get("selection_reason"):
        st.info(f"**Model Selection Rationale:** {eval_data['selection_reason']}")

    tm = eval_data["test_metrics"]
    cv = eval_data["cv_metrics"]
    test_rows = eval_data["test_rows"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card(
            "PR-AUC (Test)",
            value=f"{tm['pr_auc']:.4f}",
            note=f"5-fold CV: {cv.get('pr_auc_mean', 0):.4f} ± {cv.get('pr_auc_std', 0):.4f}",
        )
    with k2:
        kpi_card(
            "ROC-AUC (Test)",
            value=f"{tm['roc_auc']:.4f}",
            note=f"5-fold CV: {cv.get('roc_auc_mean', 0):.4f} ± {cv.get('roc_auc_std', 0):.4f}",
        )
    with k3:
        kpi_card(
            "Recall — Churn (Test)",
            value=f"{tm['recall']:.4f}",
            note=f"Precision: {tm['precision']:.4f} · F1: {tm['f1']:.4f}",
        )
    with k4:
        kpi_card(
            "Brier Score (Test)",
            value=f"{tm['brier_score']:.4f}",
            note=f"Accuracy: {tm['accuracy']:.4f} · Threshold: {eval_data['evaluated_threshold']:.2f}",
        )

    curves = tm.get("curves", {})
    source_label = f"held-out test set ({test_rows:,} rows)"

    c1, c2 = st.columns(2)
    with c1:
        render_chart_card(
            key="perf_roc",
            title="ROC curve",
            subtitle="Held-out test set true positive vs false positive rate",
            fig=build_roc_curve_chart(curves.get("roc", {}), eval_data["name"], tm["roc_auc"]),
            source=source_label,
            row_count=test_rows,
        )
    with c2:
        render_chart_card(
            key="perf_pr",
            title="Precision-Recall curve",
            subtitle="Prioritized metric for imbalanced churn detection",
            fig=build_pr_curve_chart(curves.get("pr", {}), eval_data["name"], tm["pr_auc"]),
            source=source_label,
            row_count=test_rows,
        )

    c3, c4 = st.columns(2)
    with c3:
        render_chart_card(
            key="perf_cm",
            title="Confusion matrix",
            subtitle=f"Evaluated at threshold {eval_data['evaluated_threshold']:.2f}",
            fig=build_confusion_matrix_chart(tm.get("confusion_matrix", [[0, 0], [0, 0]])),
            source=source_label,
            row_count=test_rows,
        )
    with c4:
        render_chart_card(
            key="perf_cal",
            title="Calibration reliability curve",
            subtitle="Calibrated predicted probabilities vs observed churn fraction",
            fig=build_calibration_curve_chart(
                curves.get("calibration", {}), eval_data["name"], tm["brier_score"]
            ),
            source=source_label,
            row_count=test_rows,
        )

    st.subheader("Four-Model Cross-Validation & Held-Out Test Comparison")
    comp = eval_data.get("comparison_table", [])
    if comp:
        comp_df = pd.DataFrame(comp)
        display_cols = [
            "name",
            "is_selected",
            "cv_pr_auc_mean",
            "cv_pr_auc_std",
            "cv_roc_auc_mean",
            "cv_recall_mean",
            "test_pr_auc",
            "test_roc_auc",
            "test_recall",
            "test_precision",
            "test_f1",
            "test_accuracy",
            "test_brier_score",
            "threshold",
            "training_seconds",
        ]
        present_cols = [c for c in display_cols if c in comp_df.columns]
        st.dataframe(comp_df[present_cols], width="stretch", hide_index=True)

    majority = eval_data.get("majority_baseline") or {}
    if majority:
        m_test = majority.get("test_metrics", {})
        st.caption(
            f"Majority-class baseline — CV PR-AUC: {majority.get('cv_pr_auc_mean', 0):.4f} · "
            f"Test Accuracy: {m_test.get('accuracy', 0):.4f} · Test Recall (Churn): {m_test.get('recall', 0):.4f} · "
            f"Test PR-AUC: {m_test.get('pr_auc', 0):.4f}"
        )

    t_cls, t_grp, t_params = st.tabs(
        ["Classification Report", "Demographic Group Checks", "Selected Hyperparameters"]
    )
    with t_cls:
        cls_rep = tm.get("classification_report", {})
        rep_rows = [
            {"Class / Avg": key, **val}
            for key, val in cls_rep.items()
            if isinstance(val, dict)
        ]
        if rep_rows:
            st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)

    with t_grp:
        st.caption(
            "gender and SeniorCitizen are excluded from model training features; evaluated here on held-out test predictions for fairness monitoring."
        )
        for grp_col, grp_rows in (eval_data.get("group_metrics") or {}).items():
            st.markdown(f"**{grp_col}**")
            st.dataframe(pd.DataFrame(grp_rows), width="stretch", hide_index=True)

    with t_params:
        st.json(chosen_model.get("params", {}))


render()
