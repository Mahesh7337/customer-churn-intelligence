from html import escape

import streamlit as st


def render_empty_state(
    title: str,
    reason: str,
    action_label: str | None = None,
    action_page: str | None = None,
) -> None:
    """Render a dashed empty-state card with an optional navigation button."""
    st.html(
        f'<div class="empty-state">'
        f'<div class="empty-state-title">{escape(title)}</div>'
        f'<div class="empty-state-reason">{escape(reason)}</div>'
        f"</div>"
    )
    if action_label and action_page:
        col1, col2, col3 = st.columns([2, 1, 2])
        with col2:
            if st.button(action_label, type="primary", width="stretch", key=f"empty_{title}"):
                st.switch_page(action_page)


def render_api_error(message: str, detail: str | None = None, retry_key: str = "retry_api") -> None:
    """Render a plain-language API error alert with technical detail expander and Retry button."""
    st.error(message)
    if detail:
        with st.expander("Technical detail"):
            st.code(detail, language="text")
    if st.button("Retry", key=retry_key):
        st.rerun()
