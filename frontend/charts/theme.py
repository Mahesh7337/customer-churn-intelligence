from typing import Any

import plotly.graph_objects as go
import plotly.io as pio

CHURN_COLORWAY = ["#2563EB", "#0EA5E9", "#6366F1", "#14B8A6", "#94A3B8"]


def register_churn_template() -> None:
    """Register and activate the shared 'churn' Plotly template."""
    template = go.layout.Template(
        layout=go.Layout(
            autosize=True,
            font=dict(family="Inter, sans-serif", size=12, color="#0F172A"),
            colorway=CHURN_COLORWAY,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=56, r=24, t=44, b=52),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.04,
                xanchor="left",
                x=0,
                font=dict(size=11, color="#334155"),
                bgcolor="rgba(255,255,255,0.85)",
            ),
            hoverlabel=dict(
                bgcolor="#0F172A",
                bordercolor="#0F172A",
                font=dict(family="Inter, sans-serif", size=12, color="#FFFFFF"),
            ),
            xaxis=dict(
                automargin=True,
                showgrid=False,
                linecolor="#E2E8F0",
                linewidth=1,
                tickfont=dict(color="#475569", size=11),
                title=dict(font=dict(color="#334155", size=12), standoff=12),
            ),
            yaxis=dict(
                automargin=True,
                showgrid=True,
                gridcolor="#E2E8F0",
                gridwidth=1,
                zeroline=False,
                linecolor="#E2E8F0",
                tickfont=dict(color="#475569", size=11),
                title=dict(font=dict(color="#334155", size=12), standoff=10),
            ),
        )
    )
    pio.templates["churn"] = template
    pio.templates.default = "churn"


def apply_standard_layout(
    fig: go.Figure,
    *,
    height: int = 380,
    margin: dict[str, int] | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    show_legend: bool = False,
    extra: dict[str, Any] | None = None,
) -> go.Figure:
    """Apply consistent responsive sizing, automargins, and typography to any Plotly figure."""
    resolved_margin = dict(margin or {"l": 56, "r": 24, "t": 48, "b": 56})
    if show_legend:
        resolved_margin["t"] = max(int(resolved_margin.get("t", 48)), 56)
    resolved_margin["b"] = max(int(resolved_margin.get("b", 56)), 52)

    layout_kwargs: dict[str, Any] = {
        "autosize": True,
        "height": height,
        "margin": resolved_margin,
        "showlegend": show_legend,
    }
    if xaxis_title is not None:
        layout_kwargs.setdefault("xaxis", {})["title_text"] = xaxis_title
    if yaxis_title is not None:
        layout_kwargs.setdefault("yaxis", {})["title_text"] = yaxis_title

    if extra:
        for key, val in extra.items():
            if isinstance(val, dict) and isinstance(layout_kwargs.get(key), dict):
                layout_kwargs[key] = {**layout_kwargs[key], **val}
            else:
                layout_kwargs[key] = val

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


PLOTLY_CONFIG = {
    "responsive": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d",
        "pan2d",
        "select2d",
        "lasso2d",
        "zoomIn2d",
        "zoomOut2d",
        "autoScale2d",
        "resetScale2d",
    ],
}
