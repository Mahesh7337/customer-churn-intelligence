from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager

logger = logging.getLogger("churn_frontend.perf")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


@contextmanager
def track_page_load(page_name: str) -> Generator[None, None, None]:
    """Measure and log internal Streamlit page render latency without touching UI."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info("page_render=%s duration_ms=%.1f", page_name, elapsed_ms)


def log_api_timing(path: str, elapsed_ms: float, *, cache_status: str) -> None:
    """Log internal API call duration and cache hit/miss status."""
    logger.info("api_call=%s cache=%s duration_ms=%.1f", path, cache_status, elapsed_ms)
