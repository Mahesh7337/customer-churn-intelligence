import sys
from pathlib import Path

# Ensure project root is importable when running `streamlit run frontend/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from frontend.charts.theme import register_churn_template  # noqa: E402
from frontend.perf import track_page_load  # noqa: E402

st.set_page_config(
    page_title="Churn Intelligence",
    page_icon=":material/analytics:",
    layout="wide",
)

register_churn_template()

CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"
if CSS_PATH.exists():
    st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")

if "selected_customer_id" not in st.session_state:
    st.session_state["selected_customer_id"] = None


def _page(file_name: str, title: str, icon: str, default: bool = False) -> st.Page:
    return st.Page(
        f"views/{file_name}.py",
        title=title,
        icon=f":material/{icon}:",
        default=default,
    )


with st.sidebar:
    st.html(
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-title">Churn Intelligence</div>'
        '<div class="sidebar-brand-sub">Retention Analytics Platform</div>'
        "</div>"
    )

nav = st.navigation(
    {
        "Overview": [
            _page("overview", "Executive Overview", "dashboard", default=True),
            _page("eda", "Exploratory Analysis", "query_stats"),
        ],
        "Customers": [
            _page("customers", "Customer Management", "group"),
            _page("segments", "Customer Segmentation", "scatter_plot"),
        ],
        "Prediction": [
            _page("predict", "Churn Prediction", "online_prediction"),
            _page("shap", "SHAP Explainability", "insights"),
            _page("retention", "Retention Recommendations", "handshake"),
            _page("history", "Prediction History", "history"),
        ],
        "Model": [
            _page("performance", "Model Performance", "speed"),
            _page("monitoring", "Model Monitoring", "monitor_heart"),
        ],
        "System": [_page("settings", "Settings", "settings")],
    }
)

with track_page_load(nav.title):
    nav.run()
