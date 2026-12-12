from html import escape

import streamlit as st


def risk_badge_html(risk_band: str | None) -> str:
    """Return escaped HTML for a High, Medium, Low, or Not scored risk pill."""
    normalized = (risk_band or "").strip().lower()
    if normalized in {"high", "medium", "low"}:
        label = normalized.capitalize()
        return f'<span class="risk-badge {normalized}">{escape(label)}</span>'
    return '<span class="risk-badge unscored">Not scored</span>'


def render_risk_badge(risk_band: str | None) -> None:
    """Render a risk pill in Streamlit."""
    st.html(risk_badge_html(risk_band))
