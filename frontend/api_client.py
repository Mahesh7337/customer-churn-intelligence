import hashlib
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

from frontend.perf import log_api_timing

load_dotenv()

_CACHE_EPOCH: int = 0


def invalidate_frontend_cache() -> None:
    """Clear Streamlit cached API responses after any mutating backend operation."""
    global _CACHE_EPOCH
    _CACHE_EPOCH += 1
    st.cache_data.clear()


@st.cache_resource(show_spinner=False)
def _get_shared_http_client(timeout: float) -> httpx.Client:
    """Reuse a single HTTP keep-alive connection pool across Streamlit page switches."""
    return httpx.Client(
        timeout=timeout,
        limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
    )


def _perform_raw_http_request(
    *,
    method: str,
    base_url: str,
    path: str,
    headers: dict[str, str],
    timeout: float,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    error_context: str = "request data",
) -> Any:
    url = f"{base_url}{path}"
    cleaned_params = {k: v for k, v in (params or {}).items() if v is not None}
    t0 = time.perf_counter()
    try:
        client = _get_shared_http_client(timeout)
        response = client.request(
            method=method,
            url=url,
            headers=headers,
            params=cleaned_params,
            json=json_body,
            files=files,
        )
        response.raise_for_status()
        log_api_timing(path, (time.perf_counter() - t0) * 1000.0, cache_status="live")
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise APIError(
            message=f"The backend API returned an error while trying to {error_context}.",
            status_code=exc.response.status_code,
            detail=exc.response.text,
        ) from exc
    except httpx.RequestError as exc:
        raise APIError(
            message="Unable to reach the backend API. Verify FastAPI is running.",
            detail=str(exc),
        ) from exc


@st.cache_data(ttl=5, show_spinner=False)
def _cached_get_health(
    base_url: str, _api_key_hash: str, timeout: float, epoch: int, _raw_api_key: str
) -> dict[str, Any]:
    _ = (_api_key_hash, epoch)
    headers = {"Accept": "application/json"}
    if _raw_api_key:
        headers["X-API-Key"] = _raw_api_key
    return _perform_raw_http_request(
        method="GET",
        base_url=base_url,
        path="/health",
        headers=headers,
        timeout=timeout,
        error_context="check health",
    )


@st.cache_data(ttl=120, show_spinner=False)
def _cached_get_data(
    base_url: str,
    _api_key_hash: str,
    path: str,
    params_items: tuple[tuple[str, Any], ...],
    error_context: str,
    timeout: float,
    epoch: int,
    _raw_api_key: str,
) -> Any:
    _ = (_api_key_hash, epoch)
    headers = {"Accept": "application/json"}
    if _raw_api_key:
        headers["X-API-Key"] = _raw_api_key
    return _perform_raw_http_request(
        method="GET",
        base_url=base_url,
        path=path,
        headers=headers,
        timeout=timeout,
        params=dict(params_items),
        error_context=error_context,
    )


@dataclass
class APIError(Exception):
    """Structured exception raised when FastAPI communication fails."""

    message: str
    status_code: int | None = None
    detail: str | None = None

    def __str__(self) -> str:
        return self.message


class ChurnAPIClient:
    """HTTP client for all frontend communication with the FastAPI backend."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("API_BASE_URL") or "http://127.0.0.1:8000/api/v1"
        ).rstrip("/")
        self.api_key = api_key or os.getenv("API_KEY") or ""
        self.timeout = timeout

    def _headers(self, override_key: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        key = override_key if override_key is not None else self.api_key
        if key:
            headers["X-API-Key"] = key
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        override_key: str | None = None,
        error_context: str = "request data",
    ) -> dict[str, Any]:
        """Execute an HTTP request against FastAPI with unified error mapping."""
        url = f"{self.base_url}{path}"
        cleaned_params = {k: v for k, v in (params or {}).items() if v is not None}
        _ = (url, cleaned_params)
        if method.upper() != "GET":
            res = _perform_raw_http_request(
                method=method,
                base_url=self.base_url,
                path=path,
                headers=self._headers(override_key),
                timeout=self.timeout,
                params=params,
                json_body=json_body,
                files=files,
                error_context=error_context,
            )
            invalidate_frontend_cache()
            return res
        return _perform_raw_http_request(
            method=method,
            base_url=self.base_url,
            path=path,
            headers=self._headers(override_key),
            timeout=self.timeout,
            params=params,
            json_body=json_body,
            files=files,
            error_context=error_context,
        )

    def _get_cached(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        error_context: str = "request data",
    ) -> Any:
        # Respect direct monkeypatching of _request during unit tests
        if type(self)._request is not _ORIG_REQUEST:
            return self._request("GET", path, params=params, error_context=error_context)

        t0 = time.perf_counter()
        cleaned = tuple(
            sorted((k, v) for k, v in (params or {}).items() if v is not None)
        )
        key_hash = hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()[:12]
        result = _cached_get_data(
            self.base_url,
            key_hash,
            path,
            cleaned,
            error_context,
            self.timeout,
            _CACHE_EPOCH,
            self.api_key,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        if elapsed < 5.0:
            log_api_timing(path, elapsed, cache_status="hit")
        return result

    def get_health(self) -> dict[str, Any]:
        """Fetch /api/v1/health status from the backend API (short 5s TTL cache)."""
        if type(self)._request is not _ORIG_REQUEST:
            return self._request("GET", "/health", error_context="check health")
        key_hash = hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()[:12]
        return _cached_get_health(
            self.base_url, key_hash, self.timeout, _CACHE_EPOCH, self.api_key
        )

    def get_dataset_stats(
        self,
        contract: str | None = None,
        tenure_band: str | None = None,
        internet_service: str | None = None,
    ) -> dict[str, Any]:
        """Fetch actual dataset statistics from /api/v1/datasets/stats."""
        return self._get_cached(
            "/datasets/stats",
            params={
                "contract": contract,
                "tenure_band": tenure_band,
                "internet_service": internet_service,
            },
            error_context="load dataset statistics",
        )

    def get_dashboard_summary(
        self,
        contract: str | None = None,
        tenure_band: str | None = None,
        internet_service: str | None = None,
    ) -> dict[str, Any]:
        """Fetch Executive Overview summary from /api/v1/dashboard/summary."""
        return self._get_cached(
            "/dashboard/summary",
            params={
                "contract": contract,
                "tenure_band": tenure_band,
                "internet_service": internet_service,
            },
            error_context="load dashboard summary",
        )

    def get_customers(
        self,
        search: str | None = None,
        contract: str | None = None,
        internet_service: str | None = None,
        tenure_min: int | None = None,
        tenure_max: int | None = None,
        page: int = 1,
        page_size: int = 50,
        sort: str = "customer_id",
    ) -> dict[str, Any]:
        """Fetch paginated customers from /api/v1/customers."""
        return self._get_cached(
            "/customers",
            params={
                "search": search,
                "contract": contract,
                "internet_service": internet_service,
                "tenure_min": tenure_min,
                "tenure_max": tenure_max,
                "page": page,
                "page_size": page_size,
                "sort": sort,
            },
            error_context="load customer register",
        )

    def get_customer(self, customer_id: str) -> dict[str, Any]:
        """Fetch a single customer profile by ID."""
        return self._get_cached(f"/customers/{customer_id}", error_context="load customer profile")

    def get_eda_report(self) -> dict[str, Any]:
        """Fetch full EDA, data quality, correlation, and engineered feature report."""
        return self._get_cached("/datasets/eda", error_context="load exploratory data analysis report")

    def predict_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Score a single customer via POST /api/v1/predictions."""
        return self._request(
            "POST",
            "/predictions",
            json_body=payload,
            error_context="predict customer churn",
        )

    def predict_batch(self, filename: str, content_bytes: bytes) -> dict[str, Any]:
        """Score a CSV upload via POST /api/v1/predictions/batch."""
        return self._request(
            "POST",
            "/predictions/batch",
            files={"file": (filename, content_bytes, "text/csv")},
            error_context="score batch CSV",
        )

    def get_models(self) -> dict[str, Any]:
        """List all registered model versions via GET /api/v1/models."""
        return self._get_cached("/models", error_context="load trained models")

    def get_model_evaluation(
        self, model_id: str, threshold: float | None = None
    ) -> dict[str, Any]:
        """Fetch evaluation curves, metrics, and comparison table for a model."""
        return self._get_cached(
            f"/models/{model_id}/evaluation",
            params={"threshold": threshold},
            error_context="load model evaluation",
        )

    def get_global_shap(self, model_version: str | None = None) -> dict[str, Any]:
        """Fetch global SHAP feature importance, beeswarm points, and dependence data."""
        return self._get_cached(
            "/explain/global",
            params={"model_version": model_version},
            error_context="load global SHAP explanations",
        )

    def get_customer_shap(self, customer_id: str) -> dict[str, Any]:
        """Fetch local SHAP explanation for an individual customer ID."""
        return self._get_cached(
            f"/explain/customer/{customer_id}",
            error_context="load customer SHAP explanation",
        )

    def get_prediction_explanation(self, prediction_id: str) -> dict[str, Any]:
        """Fetch local SHAP explanation for a specific prediction UUID."""
        return self._get_cached(
            f"/predictions/{prediction_id}/explanation",
            error_context="load prediction SHAP explanation",
        )

    def run_segmentation(self, k: int | None = None) -> dict[str, Any]:
        """Run K-Means clustering across k=2..8 (or a requested k) and persist results."""
        return self._request(
            "POST",
            "/segments/run",
            json_body={"k": k},
            error_context="run customer segmentation",
        )

    def get_segmentation(
        self,
        *,
        cluster_no: int | None = None,
        contract: str | None = None,
        internet_service: str | None = None,
    ) -> dict[str, Any]:
        """Fetch the active K-Means segmentation overview with optional filters."""
        params: dict[str, Any] = {}
        if cluster_no is not None:
            params["cluster_no"] = cluster_no
        if contract and contract != "All":
            params["contract"] = contract
        if internet_service and internet_service != "All":
            params["internet_service"] = internet_service
        return self._get_cached(
            "/segments",
            params=params or None,
            error_context="load customer segmentation",
        )

    def get_cluster_profiles(self) -> dict[str, Any]:
        """Fetch cluster profiles for the active segmentation run."""
        return self._get_cached(
            "/segments/clusters",
            error_context="load cluster profiles",
        )

    def get_customer_segment(self, customer_id: str) -> dict[str, Any]:
        """Look up cluster assignment and profile for an individual customer ID."""
        return self._get_cached(
            f"/segments/customer/{customer_id}",
            error_context="lookup customer cluster",
        )

    def rename_cluster(self, cluster_id: str, name: str) -> dict[str, Any]:
        """Rename a persisted cluster in the active segmentation run."""
        return self._request(
            "PATCH",
            f"/segments/clusters/{cluster_id}",
            json_body={"name": name},
            error_context="rename cluster",
        )

    def generate_recommendations(
        self,
        *,
        prediction_id: str | None = None,
        include_historical_churned: bool = False,
    ) -> dict[str, Any]:
        """Run retention rule evaluation across scored customers and persist actions."""
        body: dict[str, Any] = {"include_historical_churned": include_historical_churned}
        if prediction_id is not None:
            body["prediction_id"] = prediction_id
        return self._request(
            "POST",
            "/recommendations/generate",
            json_body=body,
            error_context="generate retention recommendations",
        )

    def get_recommendations(
        self,
        *,
        risk_band: str | None = None,
        status: str | None = None,
        channel: str | None = None,
        rule_code: str | None = None,
        search: str | None = None,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        """Fetch paginated, revenue-prioritized retention work queue."""
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if risk_band and risk_band != "All":
            params["risk_band"] = risk_band
        if status and status != "All":
            params["status"] = status
        if channel and channel != "All":
            params["channel"] = channel
        if rule_code and rule_code != "All":
            params["rule_code"] = rule_code
        if search:
            params["search"] = search.strip()
        return self._get_cached(
            "/recommendations",
            params=params,
            error_context="load retention work queue",
        )

    def get_customer_recommendations(self, customer_id: str) -> dict[str, Any]:
        """Look up risk classification and ranked retention actions for a customer ID."""
        return self._get_cached(
            f"/recommendations/customer/{customer_id}",
            error_context="load customer retention recommendations",
        )

    def update_recommendation(
        self,
        recommendation_id: str,
        *,
        status: str,
        owner: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Update workflow status, owner, and notes on a recommendation action."""
        return self._request(
            "PATCH",
            f"/recommendations/{recommendation_id}",
            json_body={"status": status, "owner": owner, "notes": notes},
            error_context="update recommendation status",
        )

    def get_retention_rules(self) -> dict[str, Any]:
        """Fetch configured retention rules from the backend."""
        return self._get_cached(
            "/rules",
            error_context="load retention rules",
        )

    def get_risk_thresholds(self) -> dict[str, Any]:
        """Fetch configured Medium and High churn probability cut-offs."""
        return self._get_cached(
            "/recommendations/thresholds",
            error_context="load risk thresholds",
        )

    def update_risk_thresholds(
        self,
        *,
        medium_cutoff: float,
        high_cutoff: float,
        admin_key: str,
    ) -> dict[str, Any]:
        """Update configurable risk cut-offs (requires ADMIN_API_KEY)."""
        return self._request(
            "PUT",
            "/recommendations/thresholds",
            json_body={"medium_cutoff": medium_cutoff, "high_cutoff": high_cutoff},
            override_key=admin_key,
            error_context="update risk classification thresholds",
        )

    def get_prediction_history(
        self,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        risk_band: str | None = None,
        predicted_churn: bool | None = None,
        model_version: str | None = None,
        source: str | None = None,
        search: str | None = None,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        """Fetch paginated, filtered prediction audit history."""
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if date_from:
            params["date_from"] = date_from
        if date_to:
            params["date_to"] = date_to
        if risk_band and risk_band != "All":
            params["risk_band"] = risk_band
        if predicted_churn is not None:
            params["predicted_churn"] = predicted_churn
        if model_version and model_version != "All":
            params["model_version"] = model_version
        if source and source != "All":
            params["source"] = source
        if search and search.strip():
            params["search"] = search.strip()
        return self._get_cached(
            "/predictions/history",
            params=params,
            error_context="load prediction history",
        )

    def export_prediction_history(
        self,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        risk_band: str | None = None,
        predicted_churn: bool | None = None,
        model_version: str | None = None,
        source: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all matching prediction history rows for CSV export."""
        params: dict[str, Any] = {}
        if date_from:
            params["date_from"] = date_from
        if date_to:
            params["date_to"] = date_to
        if risk_band and risk_band != "All":
            params["risk_band"] = risk_band
        if predicted_churn is not None:
            params["predicted_churn"] = predicted_churn
        if model_version and model_version != "All":
            params["model_version"] = model_version
        if source and source != "All":
            params["source"] = source
        if search and search.strip():
            params["search"] = search.strip()
        return self._get_cached(
            "/predictions/history/export",
            params=params or None,
            error_context="export filtered prediction history",
        )

    def get_prediction_detail(self, prediction_id: str) -> dict[str, Any]:
        """Fetch full prediction details including customer info, SHAP, and recommendations."""
        return self._get_cached(
            f"/predictions/{prediction_id}",
            error_context="load prediction details",
        )

    def get_monitoring_overview(self, window_days: int | None = None) -> dict[str, Any]:
        """Fetch model metadata, saved evaluation, prediction telemetry, DQ, drift, and alerts."""
        params = {"window_days": window_days} if window_days is not None else None
        return self._get_cached(
            "/monitoring",
            params=params,
            error_context="load model monitoring data",
        )

    def run_monitoring_snapshot(self, window_days: int = 30) -> dict[str, Any]:
        """Trigger and persist a MonitoringReport snapshot against baseline_stats.json."""
        return self._request(
            "POST",
            "/monitoring/run",
            json_body={"window_days": window_days},
            error_context="run monitoring check",
        )


_ORIG_REQUEST = ChurnAPIClient._request


def get_api_client() -> ChurnAPIClient:
    """Create a configured ChurnAPIClient instance."""
    return ChurnAPIClient()
