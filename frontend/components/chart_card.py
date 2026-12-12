from html import escape

import plotly.graph_objects as go
import streamlit as st

from frontend.charts.theme import PLOTLY_CONFIG


def render_chart_card(
    key: str,
    title: str,
    subtitle: str,
    fig: go.Figure | None = None,
    source: str | None = None,
    row_count: int | None = None,
    missing_reason: str = "dataset or model output",
) -> None:
    """Render a bordered chart card with responsive Plotly chart and source/count footer."""
    with st.container(key=f"chart_{key}"):
        st.html(
            f'<div class="chart-title">{escape(title)}</div>'
            f'<div class="chart-subtitle">{escape(subtitle)}</div>'
        )
        if fig is None:
            st.html(
                f'<div class="empty-state">'
                f'<div class="empty-state-title">Awaiting data</div>'
                f'<div class="empty-state-reason">Chart unavailable until {escape(missing_reason)} is ready.</div>'
                f"</div>"
            )
        else:
            st.plotly_chart(fig, theme=None, width="stretch", config=PLOTLY_CONFIG)
            src = escape(source or "API")
            cnt = f"{row_count:,}" if row_count is not None else "0"
            st.html(f'<div class="chart-footer">Source: {src} · Rows: {cnt}</div>')
