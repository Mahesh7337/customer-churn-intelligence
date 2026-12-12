from frontend.charts.builders import (
    build_calibration_curve_chart,
    build_churn_by_tenure_chart,
    build_churn_distribution_donut,
    build_churn_rate_bar_chart,
    build_cluster_metric_bar,
    build_cluster_stacked_dist_bar,
    build_confusion_matrix_chart,
    build_correlation_heatmap,
    build_elbow_chart,
    build_model_version_volume_chart,
    build_numeric_churn_histogram,
    build_pca_cluster_scatter,
    build_pr_curve_chart,
    build_prediction_volume_trend_chart,
    build_probability_gauge,
    build_probability_histogram_chart,
    build_psi_drift_bar_chart,
    build_retention_rule_bar_chart,
    build_retention_status_donut,
    build_risk_split_donut,
    build_roc_curve_chart,
    build_shap_beeswarm_chart,
    build_shap_dependence_chart,
    build_shap_importance_bar,
    build_shap_waterfall_chart,
    build_silhouette_chart,
    build_target_correlation_bar,
)
from frontend.charts.theme import PLOTLY_CONFIG, register_churn_template


def test_plotly_template_and_config_are_responsive() -> None:
    """Shared Plotly template enables autosize, automargin, and responsive config."""
    register_churn_template()
    assert PLOTLY_CONFIG["responsive"] is True
    assert PLOTLY_CONFIG["displaylogo"] is False


def test_bar_chart_switches_orientation_for_long_labels_and_shows_data_labels() -> None:
    """Short labels use vertical bars; long payment labels auto-switch to horizontal bars."""
    contract_rows = [
        {"group": "Month-to-month", "total": 3875, "churned": 1655, "churn_rate": 42.71},
        {"group": "One year", "total": 1473, "churned": 166, "churn_rate": 11.27},
        {"group": "Two year", "total": 1695, "churned": 48, "churn_rate": 2.83},
    ]
    fig_v = build_churn_rate_bar_chart(contract_rows, "Contract type")
    assert fig_v.data[0].orientation != "h"
    assert list(fig_v.data[0].text) == ["42.7%", "11.3%", "2.8%"]
    assert fig_v.layout.autosize is True
    assert fig_v.layout.xaxis.automargin is True
    assert fig_v.layout.yaxis.automargin is True
    assert fig_v.layout.yaxis.ticksuffix == "%"

    payment_rows = [
        {"group": "Bank transfer (automatic)", "total": 1544, "churned": 258, "churn_rate": 16.71},
        {"group": "Electronic check", "total": 2365, "churned": 1071, "churn_rate": 45.29},
    ]
    fig_h = build_churn_rate_bar_chart(payment_rows, "Payment method")
    assert fig_h.data[0].orientation == "h"
    assert list(fig_h.data[0].text) == ["16.7%", "45.3%"]
    assert fig_h.layout.xaxis.ticksuffix == "%"


def test_line_donut_histogram_and_heatmap_formatting() -> None:
    """Line, donut, currency histogram, heatmap, gauge, and model charts configure readable layouts."""
    tenure_rows = [
        {"group": "0-12m", "total": 2186, "churned": 1037, "churn_rate": 47.44},
        {"group": "49+m", "total": 2239, "churned": 213, "churn_rate": 9.51},
    ]
    fig_line = build_churn_by_tenure_chart(tenure_rows)
    assert "text" in fig_line.data[0].mode
    assert list(fig_line.data[0].text) == ["47.4%", "9.5%"]

    fig_donut = build_churn_distribution_donut(
        [{"label": "Retained (No)", "count": 5174}, {"label": "Churned (Yes)", "count": 1869}]
    )
    assert fig_donut.data[0].textinfo == "percent"
    assert fig_donut.layout.showlegend is True

    fig_risk = build_risk_split_donut(
        [{"risk_band": "High", "count": 264}, {"risk_band": "Low", "count": 3897}]
    )
    assert fig_risk.layout.height == 380

    fig_hist = build_numeric_churn_histogram(
        [{"bin_start": 0.0, "bin_end": 1000.0, "retained": 500, "churned": 200}],
        "Total charges ($)",
    )
    assert fig_hist.data[0].x[0] == "$0–$1,000"
    assert fig_hist.layout.yaxis.tickformat == ","

    fig_hm = build_correlation_heatmap(["tenure", "Churn"], [[1.0, -0.35], [-0.35, 1.0]])
    assert fig_hm.layout.height == 500
    assert fig_hm.layout.xaxis.automargin is True

    fig_corr_bar = build_target_correlation_bar([{"feature": "tenure", "correlation": -0.352}])
    assert fig_corr_bar.layout.height == 500
    assert list(fig_corr_bar.data[0].text) == ["-0.352"]

    fig_gauge = build_probability_gauge(0.6257, 0.32, "high")
    assert fig_gauge.layout.height == 280

    fig_roc = build_roc_curve_chart({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}, "LR", 0.8432)
    fig_pr = build_pr_curve_chart({"recall": [0.0, 1.0], "precision": [1.0, 0.27]}, "LR", 0.6632)
    fig_cal = build_calibration_curve_chart(
        {"prob_pred": [0.1, 0.8], "prob_true": [0.12, 0.78]}, "LR", 0.1368
    )
    fig_cm = build_confusion_matrix_chart([[797, 238], [100, 274]])
    assert {fig_roc.layout.height, fig_pr.layout.height, fig_cal.layout.height, fig_cm.layout.height} == {380}
    assert len(fig_cm.layout.annotations) == 4


def test_shap_chart_builders() -> None:
    """Global importance, beeswarm, dependence, and waterfall SHAP charts build cleanly."""
    importance = [
        {"feature": "Contract", "label": "Contract type", "mean_abs_shap": 0.42},
        {"feature": "tenure", "label": "Tenure (months)", "mean_abs_shap": 0.35},
    ]
    beeswarm = [
        {"feature": "Contract", "label": "Contract type", "shap_value": 0.45, "feature_value": "Month-to-month", "normalized_value": 1.0},
        {"feature": "tenure", "label": "Tenure (months)", "shap_value": -0.30, "feature_value": 45, "normalized_value": 0.7},
    ]
    dep = {
        "feature": "tenure",
        "label": "Tenure (months)",
        "is_numeric": True,
        "feature_values": [1, 45],
        "shap_values": [0.5, -0.4],
        "color_feature": "Contract type",
        "color_values": ["Month-to-month", "Two year"],
    }
    contribs = [
        {"feature": "Contract", "label": "Contract type", "value": "Month-to-month", "shap_value": 0.45},
        {"feature": "tenure", "label": "Tenure (months)", "value": 45, "shap_value": -0.30},
    ]

    f_imp = build_shap_importance_bar(importance, output_space="log-odds")
    f_bee = build_shap_beeswarm_chart(beeswarm, importance, output_space="log-odds")
    f_dep = build_shap_dependence_chart(dep, output_space="log-odds")
    f_wf = build_shap_waterfall_chart(-0.9, contribs, output_space="log-odds")

    assert f_imp.layout.autosize is True
    assert f_bee.layout.height == 440
    assert f_dep.layout.height == 380
    assert f_wf.data[0].type == "waterfall"


def test_segmentation_chart_builders() -> None:
    """Elbow, silhouette, PCA scatter, metric bars, and stacked cluster distributions build cleanly."""
    k_eval = [
        {"k": 2, "inertia": 34890.47, "silhouette": 0.3059, "stability_ari": 0.9997},
        {"k": 3, "inertia": 27571.50, "silhouette": 0.2859, "stability_ari": 0.9991},
    ]
    clusters = [
        {
            "cluster_no": 0,
            "name": "Cluster 1",
            "customer_count": 2375,
            "avg_tenure": 56.22,
            "avg_monthly_charges": 88.88,
            "observed_churn_pct": 14.74,
            "contract_distribution": {"Two year": {"count": 1004, "pct": 42.27}},
        },
        {
            "cluster_no": 1,
            "name": "Cluster 2",
            "customer_count": 4668,
            "avg_tenure": 20.24,
            "avg_monthly_charges": 52.49,
            "observed_churn_pct": 32.54,
            "contract_distribution": {"Month-to-month": {"count": 3296, "pct": 70.61}},
        },
    ]
    pca_points = [
        {
            "customer_id": "7590-VHVEG",
            "cluster_no": 1,
            "pca_1": -1.2,
            "pca_2": 0.4,
            "tenure": 1,
            "monthly_charges": 29.85,
            "contract": "Month-to-month",
            "internet_service": "DSL",
        }
    ]

    f_elbow = build_elbow_chart(k_eval, selected_k=2)
    f_sil = build_silhouette_chart(k_eval, selected_k=2)
    f_pca = build_pca_cluster_scatter(pca_points, clusters, [0.454, 0.2311])
    f_bar = build_cluster_metric_bar(
        clusters, metric_key="avg_monthly_charges", yaxis_title="Monthly ($)", value_format="currency"
    )
    f_stack = build_cluster_stacked_dist_bar(clusters, dist_key="contract_distribution")

    assert f_elbow.layout.height == 380
    assert f_sil.layout.height == 380
    assert f_pca.layout.height == 440
    assert f_bar.layout.yaxis.tickformat == "$,.0f"
    assert f_stack.layout.barmode == "stack"


def test_retention_chart_builders() -> None:
    """Retention rule distribution bar and status donut charts build cleanly."""
    f_rules = build_retention_rule_bar_chart(
        {"R01 · Month-to-month contract upgrade": 1224, "R03 · Missing tech support add-on": 819}
    )
    f_status = build_retention_status_donut({"new": 3800, "accepted": 13})
    assert f_rules.layout.height == 360
    assert f_rules.layout.autosize is True
    assert f_status.layout.height == 360
    assert f_status.data[0].type == "pie"


def test_history_and_monitoring_chart_builders() -> None:
    """History trend, probability histogram, model volume, and PSI charts build cleanly."""
    f_trend = build_prediction_volume_trend_chart(
        [{"date": "2026-12-12", "total": 100, "high_risk": 15}]
    )
    f_hist = build_probability_histogram_chart(
        [{"bin_label": "0–10%", "count": 40}, {"bin_label": "10–20%", "count": 25}]
    )
    f_ver = build_model_version_volume_chart(
        [{"model_name": "Logistic Regression", "model_version": "v1", "count": 100}]
    )
    f_psi = build_psi_drift_bar_chart(
        [{"feature": "tenure", "psi": 0.04}, {"feature": "Contract", "psi": 0.16}]
    )

    assert f_trend.layout.height == 360
    assert f_hist.layout.height == 360
    assert f_ver.layout.height == 320
    assert f_psi.layout.height == 380
