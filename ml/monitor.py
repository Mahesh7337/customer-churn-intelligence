from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.features import normalize_to_canonical_df
from ml.predict import compute_artifact_sha256

EPSILON = 1e-4


def load_baseline_stats(artifact_path: Path) -> dict[str, Any] | None:
    """Load training baseline_stats.json next to a saved model artifact."""
    baseline_path = artifact_path.parent / "baseline_stats.json"
    if not baseline_path.is_file():
        return None
    return json.loads(baseline_path.read_text(encoding="utf-8"))


def load_model_metadata(artifact_path: Path) -> dict[str, Any]:
    """Load metadata.json saved beside a model artifact if present."""
    meta_path = artifact_path.parent / "metadata.json"
    if not meta_path.is_file():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def verify_model_artifact(artifact_path: Path, expected_sha256: str) -> dict[str, Any]:
    """Check whether the serialized model pipeline file exists and passes SHA-256."""
    if not artifact_path.is_file():
        return {
            "artifact_exists": False,
            "checksum_valid": False,
            "status": "missing",
            "message": f"Model artifact file is missing: {artifact_path.as_posix()}",
        }
    actual = compute_artifact_sha256(artifact_path)
    if actual != expected_sha256:
        return {
            "artifact_exists": True,
            "checksum_valid": False,
            "status": "checksum_mismatch",
            "message": "Model artifact SHA-256 verification failed.",
        }
    return {
        "artifact_exists": True,
        "checksum_valid": True,
        "status": "verified",
        "message": "Artifact exists and SHA-256 checksum matches registry.",
    }


def compute_psi_from_proportions(
    expected_props: list[float],
    actual_props: list[float],
) -> float:
    """Compute Population Stability Index between expected (baseline) and actual bins."""
    psi = 0.0
    for exp_p, act_p in zip(expected_props, actual_props):
        e = max(float(exp_p), EPSILON)
        a = max(float(act_p), EPSILON)
        psi += (a - e) * math.log(a / e)
    return round(float(psi), 4)


def classify_psi_band(
    psi: float,
    *,
    psi_stable_max: float = 0.10,
    psi_watch_max: float = 0.25,
) -> str:
    """Classify PSI value into stable, watch, or investigate."""
    if psi < psi_stable_max:
        return "stable"
    if psi <= psi_watch_max:
        return "watch"
    return "investigate"


def compute_numeric_feature_psi(
    values: pd.Series,
    edges: list[float],
    baseline_props: list[float],
    *,
    psi_stable_max: float = 0.10,
    psi_watch_max: float = 0.25,
) -> dict[str, Any]:
    """Compute PSI for a numeric column using baseline quantile edges."""
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return {"psi": 0.0, "status": "stable", "sample_size": 0, "actual_proportions": []}

    bounded_edges = [-float("inf"), *edges[1:-1], float("inf")]
    counts, _ = np.histogram(clean, bins=bounded_edges)
    actual_props = [round(float(c / len(clean)), 6) for c in counts]
    psi = compute_psi_from_proportions(baseline_props, actual_props)
    return {
        "psi": psi,
        "status": classify_psi_band(
            psi, psi_stable_max=psi_stable_max, psi_watch_max=psi_watch_max
        ),
        "sample_size": int(len(clean)),
        "baseline_mean": None,
        "actual_mean": round(float(np.mean(clean)), 4),
        "actual_proportions": actual_props,
    }


def compute_categorical_feature_psi(
    values: pd.Series,
    baseline_cat: dict[str, float],
    *,
    psi_stable_max: float = 0.10,
    psi_watch_max: float = 0.25,
) -> dict[str, Any]:
    """Compute PSI for a categorical column aligned to baseline category probabilities."""
    clean = values.dropna().astype(str)
    n = len(clean)
    if n == 0:
        return {"psi": 0.0, "status": "stable", "sample_size": 0}

    counts = clean.value_counts()
    categories = list(baseline_cat.keys())
    exp_props = [float(baseline_cat[c]) for c in categories]
    act_props = [float(counts.get(c, 0) / n) for c in categories]

    unseen_count = int(sum(cnt for cat, cnt in counts.items() if cat not in baseline_cat))
    if unseen_count > 0:
        exp_props.append(EPSILON)
        act_props.append(float(unseen_count / n))

    psi = compute_psi_from_proportions(exp_props, act_props)
    return {
        "psi": psi,
        "status": classify_psi_band(
            psi, psi_stable_max=psi_stable_max, psi_watch_max=psi_watch_max
        ),
        "sample_size": int(n),
    }


def evaluate_drift_against_baseline(
    *,
    live_inputs: list[dict[str, Any]],
    live_probabilities: list[float],
    baseline_stats: dict[str, Any] | None,
    min_sample_size: int = 100,
    psi_stable_max: float = 0.10,
    psi_watch_max: float = 0.25,
) -> dict[str, Any]:
    """Compute real feature and prediction score PSI only when reference & sufficient live data exist."""
    live_count = len(live_inputs)
    if baseline_stats is None:
        return {
            "available": False,
            "reason": "Training baseline statistics (baseline_stats.json) are unavailable for the active model.",
            "sample_size": live_count,
            "min_sample_size": min_sample_size,
            "overall_status": "unavailable",
            "score_psi": None,
            "score_status": None,
            "features_drifting": 0,
            "feature_drift": [],
            "score_comparison": [],
        }

    if live_count < min_sample_size:
        return {
            "available": False,
            "reason": (
                f"Drift monitoring requires at least {min_sample_size} live (single/batch) predictions; "
                f"currently {live_count} recorded."
            ),
            "sample_size": live_count,
            "min_sample_size": min_sample_size,
            "overall_status": "insufficient_data",
            "score_psi": None,
            "score_status": None,
            "features_drifting": 0,
            "feature_drift": [],
            "score_comparison": [],
        }

    canonical_df = normalize_to_canonical_df(pd.DataFrame(live_inputs))
    feature_drift: list[dict[str, Any]] = []

    for col, ref in (baseline_stats.get("numeric") or {}).items():
        if col not in canonical_df.columns:
            continue
        res = compute_numeric_feature_psi(
            canonical_df[col],
            edges=list(ref.get("edges", [])),
            baseline_props=list(ref.get("proportions", [])),
            psi_stable_max=psi_stable_max,
            psi_watch_max=psi_watch_max,
        )
        feature_drift.append(
            {
                "feature": col,
                "feature_type": "numeric",
                "psi": res["psi"],
                "status": res["status"],
                "baseline_summary": f"mean={ref.get('mean', 0):.2f}",
                "live_summary": f"mean={res.get('actual_mean', 0):.2f}",
            }
        )

    for col, ref_cat in (baseline_stats.get("categorical") or {}).items():
        if col not in canonical_df.columns:
            continue
        res = compute_categorical_feature_psi(
            canonical_df[col],
            baseline_cat=dict(ref_cat),
            psi_stable_max=psi_stable_max,
            psi_watch_max=psi_watch_max,
        )
        top_ref = max(ref_cat.items(), key=lambda kv: kv[1])[0] if ref_cat else "N/A"
        top_live = (
            str(canonical_df[col].dropna().astype(str).mode().iloc[0])
            if not canonical_df[col].dropna().empty
            else "N/A"
        )
        feature_drift.append(
            {
                "feature": col,
                "feature_type": "categorical",
                "psi": res["psi"],
                "status": res["status"],
                "baseline_summary": f"top={top_ref}",
                "live_summary": f"top={top_live}",
            }
        )

    feature_drift.sort(key=lambda item: float(item["psi"]), reverse=True)

    # Prediction probability drift
    score_ref = baseline_stats.get("score_distribution") or {}
    score_edges = list(score_ref.get("edges", []))
    score_ref_props = list(score_ref.get("proportions", []))
    score_psi: float | None = None
    score_status: str | None = None
    score_comparison: list[dict[str, Any]] = []

    if score_edges and score_ref_props and live_probabilities:
        score_res = compute_numeric_feature_psi(
            pd.Series(live_probabilities),
            edges=score_edges,
            baseline_props=score_ref_props,
            psi_stable_max=psi_stable_max,
            psi_watch_max=psi_watch_max,
        )
        score_psi = score_res["psi"]
        score_status = score_res["status"]
        for i in range(len(score_edges) - 1):
            score_comparison.append(
                {
                    "bin_label": f"{score_edges[i]:.1f}–{score_edges[i + 1]:.1f}",
                    "baseline_pct": round(float(score_ref_props[i]) * 100.0, 2),
                    "live_pct": round(float(score_res["actual_proportions"][i]) * 100.0, 2),
                }
            )

    drifting_count = sum(1 for item in feature_drift if item["status"] != "stable")
    has_investigate = any(item["status"] == "investigate" for item in feature_drift) or (
        score_status == "investigate"
    )
    has_watch = any(item["status"] == "watch" for item in feature_drift) or (
        score_status == "watch"
    )
    overall = "investigate" if has_investigate else ("watch" if has_watch else "stable")

    return {
        "available": True,
        "reason": None,
        "sample_size": live_count,
        "min_sample_size": min_sample_size,
        "overall_status": overall,
        "score_psi": score_psi,
        "score_status": score_status,
        "features_drifting": drifting_count,
        "feature_drift": feature_drift,
        "score_comparison": score_comparison,
    }
