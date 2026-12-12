from html import escape

import streamlit as st


def render_page_header(
    title: str,
    description: str,
    data_as_of: str | None = None,
    model_version: str | None = None,
    action_label: str | None = None,
    action_page: str | None = None,
) -> None:
    """Render clean page header with title, description, and optional navigation action.

    Optional data_as_of and model_version parameters are kept for internal caller
    compatibility and intentionally omitted from visible UI chrome.
    """
    _ = (data_as_of, model_version)

    if action_label and action_page:
        col_left, col_right = st.columns([4, 1], vertical_alignment="center")
        with col_left:
            st.html(
                f'<div class="page-header">'
                f'<div><h1 class="page-title">{escape(title)}</h1>'
                f'<p class="page-desc">{escape(description)}</p></div>'
                f"</div>"
            )
        with col_right:
            if st.button(action_label, type="primary", width="stretch"):
                st.switch_page(action_page)
    else:
        st.html(
            f'<div class="page-header">'
            f'<div><h1 class="page-title">{escape(title)}</h1>'
            f'<p class="page-desc">{escape(description)}</p></div>'
            f"</div>"
        )
