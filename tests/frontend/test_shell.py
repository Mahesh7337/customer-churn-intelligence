from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import APIError

APP_PATH = Path(__file__).resolve().parents[2] / "frontend" / "app.py"

MOCK_HEALTH = {
    "status": "ok",
    "api": "ok",
    "database": "connected",
    "database_dialect": "sqlite",
    "model": "none",
    "model_version": None,
    "dataset_loaded": False,
    "environment": "Test",
    "timestamp": "2026-12-12T00:00:00Z",
}

VIEW_PATHS = [
    "views/overview.py",
    "views/eda.py",
    "views/customers.py",
    "views/segments.py",
    "views/predict.py",
    "views/shap.py",
    "views/retention.py",
    "views/history.py",
    "views/performance.py",
    "views/monitoring.py",
    "views/settings.py",
]


def test_streamlit_shell_loads_with_placeholder_state() -> None:
    """Executive Overview renders placeholder cards without crashing when API has no model/data."""
    with patch("frontend.api_client.ChurnAPIClient.get_health", return_value=MOCK_HEALTH):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert not at.exception


@pytest.mark.parametrize("view_path", VIEW_PATHS)
def test_all_ten_pages_load_without_data_or_model(view_path: str) -> None:
    """Every page in the navigation renders cleanly in placeholder state."""
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=MOCK_HEALTH),
        patch("frontend.api_client.ChurnAPIClient.get_models", return_value={"models": []}),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.switch_page(view_path).run()
        assert not at.exception


def test_streamlit_shell_handles_unreachable_api() -> None:
    """Frontend renders a friendly error instead of crashing when FastAPI is offline."""
    with patch(
        "frontend.api_client.ChurnAPIClient.get_health",
        side_effect=APIError(
            message="Unable to reach the backend API.",
            detail="Connection refused",
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert not at.exception
        assert len(at.error) >= 1


def test_overview_and_customers_render_live_dataset_stats() -> None:
    """Overview and Customer Management render real API values when dataset_loaded=True."""
    loaded_health = {**MOCK_HEALTH, "dataset_loaded": True}
    mock_summary = {
        "total_customers": 7043,
        "churned_customers": 1869,
        "non_churned_customers": 5174,
        "churn_percentage": 26.54,
        "avg_monthly_charges": 64.76,
        "avg_tenure": 32.37,
        "high_risk_active_customers": None,
        "monthly_revenue_at_risk": None,
        "currency_symbol": "$",
        "churn_by_contract": [
            {"group": "Month-to-month", "total": 3875, "churned": 1655, "churn_rate": 42.71},
        ],
        "churn_by_tenure_band": [
            {"group": "0-12m", "total": 2186, "churned": 1037, "churn_rate": 47.44},
        ],
        "churn_by_internet_service": [
            {"group": "Fiber optic", "total": 3096, "churned": 1297, "churn_rate": 41.89},
        ],
        "dataset_sha256": "abc123",
        "last_ingested_at": "2026-12-12T11:55:00+00:00",
        "generated_at": "2026-12-12T11:55:00Z",
    }
    mock_customers = {
        "items": [
            {
                "customer_id": "7590-VHVEG",
                "gender": "Female",
                "senior_citizen": False,
                "tenure": 1,
                "contract": "Month-to-month",
                "internet_service": "DSL",
                "payment_method": "Electronic check",
                "monthly_charges": 29.85,
                "total_charges": 29.85,
                "churn": False,
                "probability": None,
                "risk_band": None,
            }
        ],
        "total": 1,
        "page": 1,
        "page_size": 50,
    }
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=loaded_health),
        patch(
            "frontend.api_client.ChurnAPIClient.get_dashboard_summary",
            return_value=mock_summary,
        ),
        patch("frontend.api_client.ChurnAPIClient.get_customers", return_value=mock_customers),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert not at.exception
        at.switch_page("views/customers.py").run()
        assert not at.exception


def test_eda_page_renders_live_eda_report() -> None:
    """Exploratory Data Analysis page renders live charts and audit tables when dataset is loaded."""
    loaded_health = {**MOCK_HEALTH, "dataset_loaded": True}
    mock_eda = {
        "empty": False,
        "summary": {
            "total_customers": 7043,
            "unique_customer_ids": 7043,
            "duplicate_customer_ids": 0,
            "churned_customers": 1869,
            "non_churned_customers": 5174,
            "churn_percentage": 26.54,
            "tenure_zero_customers": 11,
        },
        "data_quality": {
            "missing_values": {},
            "duplicate_customer_ids": 0,
            "outliers": [
                {
                    "feature": "MonthlyCharges",
                    "q1": 35.5,
                    "median": 70.35,
                    "q3": 89.85,
                    "iqr": 54.35,
                    "lower_fence": -46.02,
                    "upper_fence": 171.38,
                    "outlier_count": 0,
                    "outlier_pct": 0.0,
                }
            ],
            "cleaning_decisions": [
                {"column": "TotalCharges", "issue": "Blank strings", "decision": "Coerced to 0.0"}
            ],
        },
        "churn_distribution": [
            {"label": "Retained (No)", "count": 5174, "percentage": 73.46},
            {"label": "Churned (Yes)", "count": 1869, "percentage": 26.54},
        ],
        "demographics": {
            "by_gender": [
                {"group": "Female", "total": 3488, "churned": 939, "non_churned": 2549, "churn_rate": 26.92}
            ],
            "by_senior_citizen": [
                {"group": "Non-Senior (0)", "total": 5901, "churned": 1393, "non_churned": 4508, "churn_rate": 23.61}
            ],
        },
        "services": {
            "by_internet_service": [
                {"group": "Fiber optic", "total": 3096, "churned": 1297, "non_churned": 1799, "churn_rate": 41.89}
            ],
            "by_addon_count": [
                {"group": "0", "total": 2219, "churned": 476, "non_churned": 1743, "churn_rate": 21.45}
            ],
            "by_tech_support": [
                {"group": "No", "total": 3473, "churned": 1446, "non_churned": 2027, "churn_rate": 41.64}
            ],
            "by_online_security": [
                {"group": "No", "total": 3498, "churned": 1461, "non_churned": 2037, "churn_rate": 41.77}
            ],
        },
        "contracts_and_payments": {
            "by_contract": [
                {"group": "Month-to-month", "total": 3875, "churned": 1655, "non_churned": 2220, "churn_rate": 42.71}
            ],
            "by_payment_method": [
                {"group": "Electronic check", "total": 2365, "churned": 1071, "non_churned": 1294, "churn_rate": 45.29}
            ],
            "by_paperless_billing": [],
        },
        "financial_and_tenure": {
            "by_tenure_group": [
                {"group": "0-12m", "total": 2186, "churned": 1037, "non_churned": 1149, "churn_rate": 47.44}
            ],
            "monthly_charges": {
                "overall": {"mean": 64.76},
                "by_churn": {"Retained": {"mean": 61.27}, "Churned": {"mean": 74.44}},
                "histogram": [
                    {"bin_label": "18-27", "bin_start": 18.0, "bin_end": 27.0, "total": 100, "churned": 10, "retained": 90}
                ],
            },
            "total_charges": {
                "overall": {"mean": 2279.73},
                "by_churn": {"Retained": {"mean": 2549.91}, "Churned": {"mean": 1531.8}},
                "histogram": [
                    {"bin_label": "0-724", "bin_start": 0.0, "bin_end": 724.0, "total": 100, "churned": 40, "retained": 60}
                ],
            },
            "tenure": {
                "overall": {"mean": 32.37},
                "by_churn": {"Retained": {"mean": 37.57}, "Churned": {"mean": 17.98}},
                "histogram": [
                    {"bin_label": "0-6", "bin_start": 0.0, "bin_end": 6.0, "total": 100, "churned": 50, "retained": 50}
                ],
            },
        },
        "correlations": {
            "columns": ["tenure", "Churn"],
            "matrix": [[1.0, -0.352], [-0.352, 1.0]],
            "top_with_churn": [{"feature": "tenure", "correlation": -0.352}],
        },
        "feature_engineering": {
            "excluded_from_model": ["customerID", "gender", "SeniorCitizen"],
            "engineered_features": [
                {"feature": "addon_count", "type": "numeric", "mean": 2.04, "median": 2.0, "min": 0.0, "max": 6.0}
            ],
            "tenure_groups": [],
        },
        "last_ingested_at": "2026-12-12T12:00:00+00:00",
    }
    mock_overview_empty = {
        "total_customers": 7043,
        "churned_customers": 1869,
        "non_churned_customers": 5174,
        "churn_percentage": 26.54,
        "avg_monthly_charges": 64.76,
        "avg_tenure": 32.37,
        "high_risk_active_customers": None,
        "monthly_revenue_at_risk": None,
        "currency_symbol": "$",
        "churn_by_contract": [],
        "churn_by_tenure_band": [],
        "churn_by_internet_service": [],
    }
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=loaded_health),
        patch(
            "frontend.api_client.ChurnAPIClient.get_dashboard_summary",
            return_value=mock_overview_empty,
        ),
        patch("frontend.api_client.ChurnAPIClient.get_eda_report", return_value=mock_eda),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.switch_page("views/eda.py").run()
        assert not at.exception


def test_predict_and_performance_pages_with_active_model() -> None:
    """Churn Prediction and Model Performance pages render cleanly when a model is active."""
    ready_health = {
        **MOCK_HEALTH,
        "dataset_loaded": True,
        "model": "ready",
        "model_version": "v1_logistic_regression",
    }
    mock_models = {
        "models": [
            {
                "id": "11111111-1111-1111-1111-111111111111",
                "name": "Logistic Regression",
                "algorithm": "logistic_regression",
                "version": "v1_logistic_regression",
                "threshold": 0.42,
                "output_space": "probability",
                "is_active": True,
                "params": {"C": 1.0},
                "cv_metrics": {"pr_auc_mean": 0.65, "pr_auc_std": 0.02, "roc_auc_mean": 0.84, "roc_auc_std": 0.01},
                "test_metrics": {},
                "training_seconds": 1.2,
                "is_selected": True,
                "selection_reason": "Selected Logistic Regression on CV PR-AUC.",
                "created_at": "2026-12-12T12:30:00Z",
            }
        ],
        "active_model_id": "11111111-1111-1111-1111-111111111111",
        "active_version": "v1_logistic_regression",
    }
    mock_eval = {
        "id": "11111111-1111-1111-1111-111111111111",
        "name": "Logistic Regression",
        "algorithm": "logistic_regression",
        "version": "v1_logistic_regression",
        "is_active": True,
        "is_selected": True,
        "selection_reason": "Selected Logistic Regression on CV PR-AUC.",
        "default_threshold": 0.42,
        "evaluated_threshold": 0.42,
        "train_rows": 5634,
        "test_rows": 1409,
        "cv_folds": 5,
        "training_seconds": 1.2,
        "cv_metrics": {"pr_auc_mean": 0.65, "pr_auc_std": 0.02, "roc_auc_mean": 0.84, "roc_auc_std": 0.01},
        "oof_metrics": {"pr_auc": 0.65, "roc_auc": 0.84, "brier_score": 0.14},
        "test_metrics": {
            "accuracy": 0.78,
            "precision": 0.58,
            "recall": 0.74,
            "f1": 0.65,
            "roc_auc": 0.84,
            "pr_auc": 0.66,
            "brier_score": 0.14,
            "confusion_matrix": [[850, 185], [97, 277]],
            "classification_report": {
                "Retained (0)": {"precision": 0.90, "recall": 0.82, "f1-score": 0.86, "support": 1035},
                "Churned (1)": {"precision": 0.60, "recall": 0.74, "f1-score": 0.66, "support": 374},
            },
            "curves": {
                "roc": {"fpr": [0.0, 0.2, 1.0], "tpr": [0.0, 0.74, 1.0]},
                "pr": {"recall": [0.0, 0.74, 1.0], "precision": [1.0, 0.60, 0.27]},
                "calibration": {"prob_pred": [0.1, 0.5, 0.8], "prob_true": [0.11, 0.49, 0.79]},
            },
        },
        "group_metrics": {"gender": [{"group_value": "Female", "support": 700, "recall": 0.73}]},
        "majority_baseline": {"cv_pr_auc_mean": 0.265, "test_metrics": {"accuracy": 0.735, "recall": 0.0, "pr_auc": 0.265}},
        "comparison_table": [
            {
                "name": "Logistic Regression",
                "is_selected": True,
                "cv_pr_auc_mean": 0.65,
                "cv_pr_auc_std": 0.02,
                "cv_roc_auc_mean": 0.84,
                "cv_recall_mean": 0.74,
                "test_pr_auc": 0.66,
                "test_roc_auc": 0.84,
                "test_recall": 0.74,
                "test_precision": 0.60,
                "test_f1": 0.66,
                "test_accuracy": 0.78,
                "test_brier_score": 0.14,
                "threshold": 0.42,
                "training_seconds": 1.2,
            }
        ],
    }
    mock_summary = {
        "total_customers": 7043,
        "churned_customers": 1869,
        "non_churned_customers": 5174,
        "churn_percentage": 26.54,
        "avg_monthly_charges": 64.76,
        "avg_tenure": 32.37,
        "high_risk_active_customers": 450,
        "monthly_revenue_at_risk": 75000.0,
        "currency_symbol": "$",
        "churn_by_contract": [],
        "churn_by_tenure_band": [],
        "churn_by_internet_service": [],
        "risk_split": [{"risk_band": "High", "count": 450}, {"risk_band": "Medium", "count": 900}, {"risk_band": "Low", "count": 3824}],
        "priority_customers": [{"customer_id": "7590-VHVEG", "contract": "Month-to-month", "tenure": 1, "internet_service": "DSL", "monthly_charges": 29.85, "probability": 0.72, "risk_band": "high", "expected_revenue_at_risk": 21.49}],
        "active_model_summary": {"name": "Logistic Regression", "pr_auc": 0.66, "roc_auc": 0.84, "recall": 0.74},
        "last_ingested_at": "2026-12-12T12:00:00+00:00",
    }
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=ready_health),
        patch("frontend.api_client.ChurnAPIClient.get_dashboard_summary", return_value=mock_summary),
        patch("frontend.api_client.ChurnAPIClient.get_models", return_value=mock_models),
        patch("frontend.api_client.ChurnAPIClient.get_model_evaluation", return_value=mock_eval),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert not at.exception
        at.switch_page("views/predict.py").run()
        assert not at.exception
        at.switch_page("views/performance.py").run()
        assert not at.exception


def test_shap_page_renders_global_and_individual_explanations() -> None:
    """SHAP Explainability page renders global plots and individual customer waterfall."""
    ready_health = {
        **MOCK_HEALTH,
        "dataset_loaded": True,
        "model": "ready",
        "model_version": "v1_logistic_regression",
    }
    mock_global_shap = {
        "model_version": "v1_logistic_regression",
        "algorithm": "logistic_regression",
        "explainer_type": "LinearExplainer",
        "output_space": "log-odds",
        "base_value": -0.93,
        "sample_size": 2,
        "importance": [
            {
                "feature": "Contract",
                "label": "Contract type",
                "mean_abs_shap": 0.45,
                "mean_shap": 0.12,
                "std_shap": 0.31,
                "mean_positive_impact": 0.48,
                "mean_negative_impact": -0.39,
            }
        ],
        "beeswarm_points": [
            {
                "feature": "Contract",
                "label": "Contract type",
                "shap_value": 0.48,
                "feature_value": "Month-to-month",
                "normalized_value": 1.0,
            }
        ],
        "dependence": {
            "Contract": {
                "feature": "Contract",
                "label": "Contract type",
                "is_numeric": False,
                "feature_values": ["Month-to-month"],
                "shap_values": [0.48],
                "color_feature": "Tenure (months)",
                "color_values": [1],
            }
        },
        "disclaimer": "These describe the model's behaviour, not proven causes of churn.",
    }
    mock_customers = {
        "items": [{"customer_id": "7590-VHVEG"}],
        "total": 1,
        "page": 1,
        "page_size": 50,
    }
    mock_local_shap = {
        "prediction_id": "22222222-2222-2222-2222-222222222222",
        "customer_id": "7590-VHVEG",
        "model_version": "v1_logistic_regression",
        "algorithm": "logistic_regression",
        "explainer_type": "LinearExplainer",
        "output_space": "log-odds",
        "base_value": -0.93,
        "probability": 0.6257,
        "predicted_churn": True,
        "risk_band": "high",
        "threshold": 0.32,
        "contributions": [
            {
                "feature": "Contract",
                "label": "Contract type",
                "value": "Month-to-month",
                "shap_value": 0.48,
                "direction": "increases_risk",
                "sentence": "Contract type (Month-to-month) increases churn score (+0.480 log-odds).",
            }
        ],
        "top_increasing": [
            {
                "feature": "Contract",
                "label": "Contract type",
                "value": "Month-to-month",
                "shap_value": 0.48,
                "direction": "increases_risk",
                "sentence": "Contract type (Month-to-month) increases churn score (+0.480 log-odds).",
            }
        ],
        "top_decreasing": [],
        "plain_language_factors": ["Contract type (Month-to-month) increases churn score (+0.480 log-odds)."],
        "disclaimer": "These describe the model's behaviour, not proven causes of churn.",
        "cached": False,
    }
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=ready_health),
        patch("frontend.api_client.ChurnAPIClient.get_dashboard_summary", return_value={"total_customers": 7043, "churned_customers": 1869, "non_churned_customers": 5174, "churn_percentage": 26.54, "avg_monthly_charges": 64.76, "avg_tenure": 32.37, "high_risk_active_customers": 264, "monthly_revenue_at_risk": 68493.44, "currency_symbol": "$", "churn_by_contract": [], "churn_by_tenure_band": [], "churn_by_internet_service": [], "risk_split": [], "priority_customers": [], "top_drivers": []}),
        patch("frontend.api_client.ChurnAPIClient.get_global_shap", return_value=mock_global_shap) as global_mock,
        patch("frontend.api_client.ChurnAPIClient.get_customers", return_value=mock_customers),
        patch("frontend.api_client.ChurnAPIClient.get_customer_shap", return_value=mock_local_shap) as local_mock,
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.switch_page("views/shap.py").run()
        assert not at.exception
        assert global_mock.call_count == 1
        assert local_mock.call_count == 0
        at.radio(key="shap_view_mode").set_value("Individual Customer").run()
        assert not at.exception
        assert local_mock.call_count == 1


def test_segments_page_renders_live_clusters() -> None:
    """Customer Segmentation page renders live cluster metrics, diagnostics, and charts."""
    loaded_health = {**MOCK_HEALTH, "dataset_loaded": True, "model_version": "v1_lr"}
    mock_seg = {
        "run_id": "33333333-3333-3333-3333-333333333333",
        "k": 2,
        "features": ["tenure", "MonthlyCharges", "TotalCharges", "addon_count"],
        "silhouette": 0.3059,
        "inertia": 34890.47,
        "pca_variance_ratio": [0.454, 0.2311],
        "k_evaluation": [
            {"k": 2, "inertia": 34890.47, "silhouette": 0.3059, "stability_ari": 0.9997},
            {"k": 3, "inertia": 27571.5, "silhouette": 0.2859, "stability_ari": 0.9991},
        ],
        "selection_reason": "Selected k=2 based on silhouette=0.3059 and ARI=0.9997.",
        "total_customers": 7043,
        "filtered_customers": 7043,
        "clusters": [
            {
                "id": "44444444-4444-4444-4444-444444444444",
                "cluster_no": 0,
                "name": "Cluster 1",
                "customer_count": 2375,
                "customer_share_pct": 33.72,
                "avg_tenure": 56.22,
                "median_tenure": 59.0,
                "avg_monthly_charges": 88.88,
                "median_monthly_charges": 92.4,
                "avg_total_charges": 4992.31,
                "avg_addon_count": 3.95,
                "contract_distribution": {"Two year": {"count": 1004, "pct": 42.27}},
                "internet_service_distribution": {"Fiber optic": {"count": 1448, "pct": 60.97}},
                "payment_method_distribution": {"Bank transfer (automatic)": {"count": 799, "pct": 33.64}},
                "observed_churn_pct": 14.74,
                "avg_predicted_risk_pct": 15.29,
                "description": "2,375 customers with avg tenure 56.2 mo.",
            },
            {
                "id": "55555555-5555-5555-5555-555555555555",
                "cluster_no": 1,
                "name": "Cluster 2",
                "customer_count": 4668,
                "customer_share_pct": 66.28,
                "avg_tenure": 20.24,
                "median_tenure": 14.0,
                "avg_monthly_charges": 52.49,
                "median_monthly_charges": 51.02,
                "avg_total_charges": 899.62,
                "avg_addon_count": 1.07,
                "contract_distribution": {"Month-to-month": {"count": 3296, "pct": 70.61}},
                "internet_service_distribution": {"Fiber optic": {"count": 1648, "pct": 35.3}},
                "payment_method_distribution": {"Electronic check": {"count": 1745, "pct": 37.38}},
                "observed_churn_pct": 32.54,
                "avg_predicted_risk_pct": 32.23,
                "description": "4,668 customers with avg tenure 20.2 mo.",
            },
        ],
        "pca_points": [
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
        ],
        "value_x_risk": [
            {
                "value_tier": "High Value (>= median)",
                "risk_band": "High",
                "customers": 765,
                "total_monthly_charges": 65828.1,
            }
        ],
        "created_at": "2026-12-12T13:09:33Z",
    }
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=loaded_health),
        patch("frontend.api_client.ChurnAPIClient.get_dashboard_summary", return_value={"total_customers": 7043, "churned_customers": 1869, "non_churned_customers": 5174, "churn_percentage": 26.54, "avg_monthly_charges": 64.76, "avg_tenure": 32.37, "high_risk_active_customers": 264, "monthly_revenue_at_risk": 68493.44, "currency_symbol": "$", "churn_by_contract": [], "churn_by_tenure_band": [], "churn_by_internet_service": [], "risk_split": [], "priority_customers": [], "top_drivers": []}),
        patch("frontend.api_client.ChurnAPIClient.get_segmentation", return_value=mock_seg),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.switch_page("views/segments.py").run()
        assert not at.exception


def test_retention_page_renders_live_queue() -> None:
    """Retention Recommendations page renders queue metrics, charts, cards, and rules."""
    loaded_health = {**MOCK_HEALTH, "dataset_loaded": True, "model_version": "v1_lr"}
    mock_queue = {
        "queued_customers": 1277,
        "total_actions": 3813,
        "high_risk_customers": 264,
        "medium_risk_customers": 1013,
        "monthly_revenue_in_scope": 95921.2,
        "page": 1,
        "page_size": 20,
        "total_pages": 64,
        "items": [
            {
                "id": "66666666-6666-6666-6666-666666666666",
                "prediction_id": "77777777-7777-7777-7777-777777777777",
                "customer_id": "7145-FEJWU",
                "rule_id": "88888888-8888-8888-8888-888888888888",
                "rule_code": "R01",
                "rule_name": "Month-to-month contract upgrade",
                "action": "Offer a 1-year plan with a loyalty benefit",
                "channel": "Call",
                "rule_priority": 1,
                "status": "new",
                "owner": None,
                "notes": None,
                "reason": "Triggered by contract=Month-to-month; model risk High Risk (75.0%)",
                "probability": 0.7502,
                "risk_band": "high",
                "risk_label": "High Risk",
                "monthly_charges": 105.3,
                "priority_score": 79.0,
                "tenure": 12,
                "contract": "Month-to-month",
                "internet_service": "Fiber optic",
                "segment_name": "Cluster 2",
                "human_followup_recommended": True,
                "created_at": "2026-12-12T13:22:15Z",
                "updated_at": "2026-12-12T13:22:15Z",
            }
        ],
        "customer_groups": [
            {
                "customer_id": "7145-FEJWU",
                "prediction_id": "77777777-7777-7777-7777-777777777777",
                "probability": 0.7502,
                "risk_band": "high",
                "risk_label": "High Risk",
                "monthly_charges": 105.3,
                "priority_score": 79.0,
                "tenure": 12,
                "contract": "Month-to-month",
                "internet_service": "Fiber optic",
                "payment_method": "Electronic check",
                "addon_count": 4,
                "segment_name": "Cluster 2",
                "human_followup_recommended": True,
                "actions": [
                    {
                        "id": "66666666-6666-6666-6666-666666666666",
                        "prediction_id": "77777777-7777-7777-7777-777777777777",
                        "customer_id": "7145-FEJWU",
                        "rule_id": "88888888-8888-8888-8888-888888888888",
                        "rule_code": "R01",
                        "rule_name": "Month-to-month contract upgrade",
                        "action": "Offer a 1-year plan with a loyalty benefit",
                        "channel": "Call",
                        "rule_priority": 1,
                        "status": "new",
                        "owner": None,
                        "notes": None,
                        "reason": "Triggered by contract=Month-to-month; model risk High Risk (75.0%)",
                        "probability": 0.7502,
                        "risk_band": "high",
                        "risk_label": "High Risk",
                        "monthly_charges": 105.3,
                        "priority_score": 79.0,
                        "tenure": 12,
                        "contract": "Month-to-month",
                        "internet_service": "Fiber optic",
                        "segment_name": "Cluster 2",
                        "human_followup_recommended": True,
                        "created_at": "2026-12-12T13:22:15Z",
                        "updated_at": "2026-12-12T13:22:15Z",
                    }
                ],
            }
        ],
        "rule_counts": {"R01 · Month-to-month contract upgrade": 1224},
        "status_counts": {"new": 3813},
        "channel_counts": {"Call": 2258},
        "thresholds": {"medium_cutoff": 0.30, "high_cutoff": 0.60},
        "disclaimer": "Advisory suggestions based on configured rules and model risk scores.",
    }
    mock_rules = {
        "rules": [
            {
                "id": "88888888-8888-8888-8888-888888888888",
                "code": "R01",
                "name": "Month-to-month contract upgrade",
                "driver": "contract",
                "risk_bands": ["medium", "high"],
                "conditions": [{"field": "contract", "op": "eq", "value": "Month-to-month"}],
                "action": "Offer a 1-year plan with a loyalty benefit",
                "channel": "Call",
                "priority": 1,
                "enabled": True,
            }
        ]
    }
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=loaded_health),
        patch("frontend.api_client.ChurnAPIClient.get_dashboard_summary", return_value={"total_customers": 7043, "churned_customers": 1869, "non_churned_customers": 5174, "churn_percentage": 26.54, "avg_monthly_charges": 64.76, "avg_tenure": 32.37, "high_risk_active_customers": 264, "monthly_revenue_at_risk": 68493.44, "currency_symbol": "$", "churn_by_contract": [], "churn_by_tenure_band": [], "churn_by_internet_service": [], "risk_split": [], "priority_customers": [], "top_drivers": []}),
        patch("frontend.api_client.ChurnAPIClient.get_recommendations", return_value=mock_queue),
        patch("frontend.api_client.ChurnAPIClient.get_retention_rules", return_value=mock_rules),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.switch_page("views/retention.py").run()
        assert not at.exception


def test_ui_hides_technical_status_chrome_while_preserving_internal_health() -> None:
    """Technical status labels stay out of visible UI while api_health stays available internally."""
    ready_health = {
        **MOCK_HEALTH,
        "dataset_loaded": True,
        "model": "loaded",
        "model_version": "v20261212_123736_logistic_regression",
        "environment": "Development",
    }
    mock_summary = {
        "total_customers": 7043,
        "churned_customers": 1869,
        "non_churned_customers": 5174,
        "churn_percentage": 26.54,
        "avg_monthly_charges": 64.76,
        "avg_tenure": 32.37,
        "high_risk_active_customers": 264,
        "monthly_revenue_at_risk": 68493.44,
        "currency_symbol": "$",
        "churn_by_contract": [],
        "churn_by_tenure_band": [],
        "churn_by_internet_service": [],
        "risk_split": [],
        "priority_customers": [],
        "top_drivers": [],
        "last_ingested_at": "2026-12-12T00:00:00Z",
    }
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=ready_health),
        patch("frontend.api_client.ChurnAPIClient.get_dashboard_summary", return_value=mock_summary),
        patch("frontend.api_client.ChurnAPIClient.get_dataset_stats", return_value=mock_summary),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert not at.exception
        rendered_html = "\n".join(el.value for el in at.get("html"))
        for forbidden in (
            "Data as of:",
            "API:</strong>",
            "Data:</strong>",
            "Model:</strong>",
            "Env:</strong>",
            "v20261212_123736_logistic_regression",
        ):
            assert forbidden not in rendered_html
        # Business KPI stays visible and internal session_state retains health
        assert "7,043" in rendered_html
        assert at.session_state["api_health"]["model_version"] == "v20261212_123736_logistic_regression"

        at.switch_page("views/settings.py").run()
        assert not at.exception
        settings_html = "\n".join(el.value for el in at.get("html"))
        assert "v20261212_123736_logistic_regression" not in settings_html
        assert len(at.json) == 0


def test_responsive_css_supports_expanded_and_collapsed_sidebar() -> None:
    """Stylesheet removes fixed container cap and collapses sidebar track to zero when collapsed."""
    css_path = APP_PATH.parent / "assets" / "styles.css"
    css = css_path.read_text(encoding="utf-8")

    assert '[data-testid="stSidebar"][aria-expanded="true"]' in css
    assert '[data-testid="stSidebar"][aria-expanded="false"]' in css
    assert "max-width: 0 !important;" in css
    assert "max-width: 100% !important;" in css
    assert "max-width: 1440px" not in css
    assert "padding-top: clamp(3.5rem" in css
    assert "padding-bottom: 4.5rem" in css
    assert "overflow-y: visible;" in css
    assert "--navy-900: #0B1630;" in css
    assert "--blue-600: #2563EB;" in css


def test_history_and_monitoring_pages_render_live_data() -> None:
    """Prediction History and Model Monitoring render live data without errors or env chrome."""
    ready_health = {
        **MOCK_HEALTH,
        "dataset_loaded": True,
        "model": "loaded",
        "model_version": "v1_lr",
    }
    mock_history = {
        "summary": {
            "total_predictions": 7045,
            "high_risk_predictions": 932,
            "medium_risk_predictions": 1783,
            "low_risk_predictions": 4330,
            "avg_probability": 0.2653,
        },
        "page": 1,
        "page_size": 25,
        "total_pages": 282,
        "items": [
            {
                "prediction_id": "11111111-1111-1111-1111-111111111111",
                "customer_id": "7590-VHVEG",
                "created_at": "2026-12-12T12:40:00Z",
                "probability": 0.6257,
                "threshold": 0.32,
                "predicted_churn": True,
                "risk_band": "high",
                "risk_label": "High Risk",
                "model_version": "v1_lr",
                "model_name": "Logistic Regression",
                "source": "baseline",
            }
        ],
        "available_model_versions": ["v1_lr"],
        "volume_over_time": [{"date": "2026-12-12", "total": 7045, "high_risk": 932}],
        "risk_distribution": [{"risk_band": "High", "count": 932}, {"risk_band": "Low", "count": 4330}],
        "probability_histogram": [{"bin_label": "0–10%", "count": 2591}],
    }
    mock_mon = {
        "model_info": {
            "has_active_model": True,
            "name": "Logistic Regression",
            "version": "v1_lr",
            "algorithm": "logistic_regression",
            "trained_at": "2026-12-12T12:39:10Z",
            "training_dataset_sha256": "abc123",
            "train_rows": 5634,
            "test_rows": 1409,
            "cv_folds": 5,
            "threshold": 0.32,
            "calibration_method": "sigmoid",
            "artifact_exists": True,
            "checksum_valid": True,
            "status": "verified",
            "status_message": "Artifact verified.",
        },
        "performance": {
            "available": True,
            "cv_metrics": {"pr_auc_mean": 0.6527},
            "oof_metrics": {
                "pr_auc": 0.651,
                "roc_auc": 0.84,
                "recall": 0.74,
                "precision": 0.53,
                "f1": 0.62,
                "accuracy": 0.76,
                "brier_score": 0.136,
            },
            "test_metrics": {
                "pr_auc": 0.6632,
                "roc_auc": 0.8432,
                "recall": 0.7326,
                "precision": 0.5352,
                "f1": 0.6185,
                "accuracy": 0.7601,
                "brier_score": 0.1368,
                "confusion_matrix": [[797, 238], [100, 274]],
                "classification_report": {"1": {"precision": 0.54, "recall": 0.73, "f1-score": 0.62, "support": 374}},
            },
        },
        "predictions": {
            "total_predictions": 7045,
            "live_predictions_count": 2,
            "baseline_predictions_count": 7043,
            "avg_probability": 0.2653,
            "risk_distribution": [{"risk_band": "High", "count": 932}],
            "daily_trend": [{"date": "2026-12-12", "total": 7045, "high_risk": 932}],
            "volume_by_model_version": [{"model_name": "Logistic Regression", "model_version": "v1_lr", "count": 7045}],
        },
        "data_quality": {
            "dataset_loaded": True,
            "total_customers": 7043,
            "missing_values_total": 0,
            "missing_by_column": {},
            "duplicate_customer_ids": 0,
            "batch_total_rows": 0,
            "batch_rejected_rows": 0,
            "validation_status": "Healthy",
        },
        "drift": {
            "available": False,
            "reason": "Drift monitoring requires at least 100 live predictions.",
            "sample_size": 2,
            "min_sample_size": 100,
            "overall_status": "insufficient_data",
            "score_psi": None,
            "score_status": None,
            "features_drifting": 0,
            "feature_drift": [],
            "score_comparison": [],
        },
        "alerts": [
            {
                "severity": "info",
                "code": "DRIFT_UNAVAILABLE",
                "title": "Drift Monitoring Unavailable",
                "message": "Drift monitoring requires at least 100 live predictions.",
            }
        ],
        "reports": [],
    }
    with (
        patch("frontend.api_client.ChurnAPIClient.get_health", return_value=ready_health),
        patch("frontend.api_client.ChurnAPIClient.get_dashboard_summary", return_value={"total_customers": 7043, "churned_customers": 1869, "non_churned_customers": 5174, "churn_percentage": 26.54, "avg_monthly_charges": 64.76, "avg_tenure": 32.37, "high_risk_active_customers": 264, "monthly_revenue_at_risk": 68493.44, "currency_symbol": "$", "churn_by_contract": [], "churn_by_tenure_band": [], "churn_by_internet_service": [], "risk_split": [], "priority_customers": [], "top_drivers": []}),
        patch("frontend.api_client.ChurnAPIClient.get_prediction_history", return_value=mock_history),
        patch("frontend.api_client.ChurnAPIClient.export_prediction_history", return_value=mock_history["items"]),
        patch("frontend.api_client.ChurnAPIClient.get_monitoring_overview", return_value=mock_mon),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.switch_page("views/history.py").run()
        assert not at.exception
        at.switch_page("views/monitoring.py").run()
        assert not at.exception


def test_frontend_caching_and_invalidation() -> None:
    """Read-only API GET calls reuse st.cache_data and clear cleanly on cache invalidation."""
    from frontend.api_client import ChurnAPIClient, invalidate_frontend_cache

    invalidate_frontend_cache()
    client = ChurnAPIClient(base_url="http://mock-api.local/api/v1", api_key="secret-k")

    with patch(
        "frontend.api_client._perform_raw_http_request",
        return_value={"summary": {"total_customers": 7043}},
    ) as raw_mock:
        first = client.get_eda_report()
        second = client.get_eda_report()
        assert first == second
        assert raw_mock.call_count == 1

        invalidate_frontend_cache()
        third = client.get_eda_report()
        assert third == first
        assert raw_mock.call_count == 2


def test_deploy_menu_item_hidden_and_nav_preserved() -> None:
    """Built-in Deploy button/menu is disabled while all 11 dashboard pages remain active."""
    root_cfg = (APP_PATH.parent.parent / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    fe_cfg = (APP_PATH.parent / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    css = (APP_PATH.parent / "assets" / "styles.css").read_text(encoding="utf-8")
    app_src = APP_PATH.read_text(encoding="utf-8")

    assert 'toolbarMode = "viewer"' in root_cfg
    assert 'toolbarMode = "viewer"' in fe_cfg
    assert '[data-testid="stAppDeployButton"]' in css
    assert "display: none !important;" in css
    assert "deploy" not in app_src.lower()
    assert len(VIEW_PATHS) == 11
