from html import escape
from typing import Any

import streamlit as st


def kpi_card(
    label: str,
    value: Any = None,
    note: str = "",
    missing: str = "data",
    estimate: bool = False,
    formula: str | None = None,
) -> None:
    """Render a KPI card following LIVE, ESTIMATE, or PLACEHOLDER data-truth rules."""
    empty = value is None
    css = "kpi placeholder" if empty else "kpi"
    shown = "\u2014" if empty else escape(str(value))

    if empty:
        badge_html = '<span class="state-badge">Awaiting data</span>'
        resolved_note = f"Awaiting data: {missing}"
    elif estimate:
        badge_html = '<span class="state-badge estimate">Estimate</span>'
        resolved_note = f"Estimate. {note}".strip()
    else:
        badge_html = '<span class="state-badge live">Live</span>'
        resolved_note = note

    title_attr = f' title="{escape(formula)}"' if formula else ""
    st.html(
        f'<div class="{css}"{title_attr}>'
        f'<div class="kpi-top"><span class="kpi-label">{escape(label)}</span>{badge_html}</div>'
        f'<div class="kpi-value">{shown}</div>'
        f'<div class="kpi-note">{escape(resolved_note)}</div>'
        f"</div>"
    )
