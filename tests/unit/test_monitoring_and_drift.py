from pathlib import Path

from ml.monitor import (
    classify_psi_band,
    compute_psi_from_proportions,
    evaluate_drift_against_baseline,
    verify_model_artifact,
)
from ml.predict import compute_artifact_sha256


def test_psi_classification_and_thresholds() -> None:
    """Identical distributions yield PSI=0 (stable); heavy shifts classify as watch/investigate."""
    assert compute_psi_from_proportions([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert classify_psi_band(0.05) == "stable"
    assert classify_psi_band(0.15) == "watch"
    assert classify_psi_band(0.35) == "investigate"

    shifted_psi = compute_psi_from_proportions([0.8, 0.2], [0.2, 0.8])
    assert shifted_psi > 0.25
    assert classify_psi_band(shifted_psi) == "investigate"


def test_evaluate_drift_respects_missing_reference_and_min_sample_size() -> None:
    """Drift calculation refuses to invent numbers without baseline or >= min_sample_size rows."""
    no_ref = evaluate_drift_against_baseline(
        live_inputs=[{"tenure": 12}],
        live_probabilities=[0.5],
        baseline_stats=None,
        min_sample_size=100,
    )
    assert no_ref["available"] is False
    assert no_ref["overall_status"] == "unavailable"

    small = evaluate_drift_against_baseline(
        live_inputs=[{"tenure": 12}] * 10,
        live_probabilities=[0.5] * 10,
        baseline_stats={"numeric": {}, "categorical": {}},
        min_sample_size=100,
    )
    assert small["available"] is False
    assert small["overall_status"] == "insufficient_data"
    assert small["sample_size"] == 10


def test_evaluate_drift_with_real_baseline_and_sufficient_live_samples() -> None:
    """When live sample meets min_sample_size, PSI computes numeric, categorical, and score drift."""
    baseline = {
        "numeric": {
            "tenure": {
                "mean": 30.0,
                "edges": [0.0, 20.0, 40.0, 72.0],
                "proportions": [0.33, 0.34, 0.33],
            }
        },
        "categorical": {
            "Contract": {"Month-to-month": 0.5, "One year": 0.25, "Two year": 0.25}
        },
        "score_distribution": {
            "edges": [0.0, 0.5, 1.0],
            "proportions": [0.7, 0.3],
        },
    }
    # Construct 30 identical-shaped inputs vs min_sample_size=30
    live_inputs = (
        [{"tenure": 10, "Contract": "Month-to-month"}] * 10
        + [{"tenure": 30, "Contract": "Month-to-month"}] * 5
        + [{"tenure": 30, "Contract": "One year"}] * 5
        + [{"tenure": 55, "Contract": "Two year"}] * 10
    )
    live_probs = [0.2] * 21 + [0.8] * 9

    res = evaluate_drift_against_baseline(
        live_inputs=live_inputs,
        live_probabilities=live_probs,
        baseline_stats=baseline,
        min_sample_size=30,
    )
    assert res["available"] is True
    assert res["overall_status"] in {"stable", "watch", "investigate"}
    assert res["score_psi"] is not None
    assert len(res["feature_drift"]) == 2
    assert len(res["score_comparison"]) == 2


def test_verify_model_artifact_detects_missing_and_corrupted(tmp_path: Path) -> None:
    """Artifact verifier detects missing files and SHA-256 mismatches."""
    missing = verify_model_artifact(tmp_path / "missing.joblib", "abc")
    assert missing["status"] == "missing"
    assert missing["artifact_exists"] is False

    good_file = tmp_path / "model.joblib"
    good_file.write_bytes(b"real-bytes")
    digest = compute_artifact_sha256(good_file)

    ok = verify_model_artifact(good_file, digest)
    assert ok["status"] == "verified"
    assert ok["checksum_valid"] is True

    bad = verify_model_artifact(good_file, "0" * 64)
    assert bad["status"] == "checksum_mismatch"
    assert bad["checksum_valid"] is False
