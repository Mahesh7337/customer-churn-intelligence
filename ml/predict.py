from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd


class ArtifactIntegrityError(Exception):
    """Raised when a serialized model artifact is missing or fails SHA-256 verification."""


def compute_artifact_sha256(file_path: Path) -> str:
    """Compute SHA-256 digest of a serialized artifact file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_pipeline(artifact_path: Path, expected_sha256: str) -> Any:
    """Verify SHA-256 checksum before deserializing a joblib pipeline artifact."""
    if not artifact_path.is_file():
        raise ArtifactIntegrityError(f"Model artifact not found: {artifact_path}")
    actual_sha256 = compute_artifact_sha256(artifact_path)
    if actual_sha256 != expected_sha256:
        raise ArtifactIntegrityError(
            f"SHA-256 mismatch for {artifact_path}: expected {expected_sha256}, got {actual_sha256}"
        )
    return joblib.load(artifact_path)


def assign_risk_band(
    probability: float,
    medium_cutoff: float = 0.30,
    high_cutoff: float = 0.60,
) -> Literal["low", "medium", "high"]:
    """Map churn probability to Low, Medium, or High risk bands."""
    if probability >= high_cutoff:
        return "high"
    if probability >= medium_cutoff:
        return "medium"
    return "low"


def resolve_positive_class_index(pipeline: Any) -> int:
    """Resolve the column index corresponding to the positive churn class using classes_."""
    classes = getattr(pipeline, "classes_", None)
    if classes is None and hasattr(pipeline, "named_steps"):
        clf = pipeline.named_steps.get("classifier")
        classes = getattr(clf, "classes_", None)
    if classes is None:
        return 1

    class_list = list(classes)
    for target in (1, True, "1", "Yes", "yes"):
        for idx, cls_val in enumerate(class_list):
            if cls_val == target and type(cls_val) is type(target):
                return idx
            if str(cls_val).strip().lower() in {"1", "true", "yes"} and idx < len(class_list):
                return idx
    raise ValueError(f"Could not identify positive churn class inside classes_={class_list!r}.")


def predict_dataframe(
    pipeline: Any,
    df: pd.DataFrame,
    threshold: float,
    medium_cutoff: float = 0.30,
    high_cutoff: float = 0.60,
) -> list[dict[str, Any]]:
    """Run inference on a DataFrame using the saved preprocessing+classifier pipeline."""
    if df.empty:
        return []
    pos_idx = resolve_positive_class_index(pipeline)
    probs = pipeline.predict_proba(df)[:, pos_idx]
    results: list[dict[str, Any]] = []
    for prob in probs:
        p = round(float(min(max(prob, 0.0), 1.0)), 5)
        results.append(
            {
                "probability": p,
                "predicted_churn": bool(p >= float(threshold)),
                "risk_band": assign_risk_band(
                    p, medium_cutoff=medium_cutoff, high_cutoff=high_cutoff
                ),
            }
        )
    return results
