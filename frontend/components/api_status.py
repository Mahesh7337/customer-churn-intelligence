from typing import Any

import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.components.empty_state import render_api_error


def fetch_health_or_render_error(page_key: str) -> dict[str, Any] | None:
    """Query /api/v1/health via the API client and show a friendly error if unreachable."""
    client = get_api_client()
    try:
        health = client.get_health()
        st.session_state["api_health"] = health
        return health
    except APIError as exc:
        st.session_state["api_health"] = None
        render_api_error(exc.message, exc.detail, retry_key=f"retry_{page_key}")
        return None
