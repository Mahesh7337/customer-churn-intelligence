from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

DEFAULT_TRAINING_CONFIG_PATH = Path("config/training.yaml")

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}

MODEL_COMPLEXITY_ORDER = {
    "logistic_regression": 1,
    "random_forest": 2,
    "lightgbm": 3,
    "xgboost": 4,
}


def load_training_config(config_path: Path = DEFAULT_TRAINING_CONFIG_PATH) -> dict[str, Any]:
    """Load training hyperparameters, seed, and CV configuration from YAML."""
    if not config_path.is_file():
        return {}
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def count_grid_combinations(param_dist: dict[str, list[Any]]) -> int:
    """Count total discrete combinations in a search space dictionary."""
    if not param_dist:
        return 1
    total = 1
    for values in param_dist.values():
        total *= max(len(values), 1)
    return total


def build_estimator_and_search_space(
    model_key: str,
    y_train: pd.Series,
    training_config: dict[str, Any],
    random_seed: int = 42,
) -> tuple[Any, dict[str, list[Any]]]:
    """Build an uncalibrated sklearn-compatible estimator and its classifier search space."""
    models_cfg = training_config.get("models", {})
    cfg = models_cfg.get(model_key, {})
    raw_space: dict[str, list[Any]] = dict(cfg.get("search_space", {}))
    param_space = {f"classifier__{k}": list(v) for k, v in raw_space.items()}

    if model_key == "logistic_regression":
        estimator = LogisticRegression(
            class_weight=cfg.get("class_weight", "balanced"),
            max_iter=int(cfg.get("max_iter", 1000)),
            random_state=random_seed,
        )
        valid_keys = set(estimator.get_params().keys())
        filtered_space = {
            k: v for k, v in param_space.items() if k.replace("classifier__", "") in valid_keys
        }
        return estimator, filtered_space

    if model_key == "random_forest":
        estimator = RandomForestClassifier(
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=random_seed,
            n_jobs=-1,
        )
        return estimator, param_space

    if model_key == "xgboost":
        neg_count = int((y_train == 0).sum())
        pos_count = max(int((y_train == 1).sum()), 1)
        scale_pos_weight = round(neg_count / pos_count, 4)
        estimator = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_seed,
            n_jobs=2,
            tree_method="hist",
        )
        return estimator, param_space

    if model_key == "lightgbm":
        estimator = LGBMClassifier(
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=random_seed,
            n_jobs=2,
            verbose=-1,
        )
        return estimator, param_space

    raise ValueError(f"Unsupported model key: {model_key}")


def sanitize_params(params: dict[str, Any]) -> dict[str, Any]:
    """Strip pipeline prefix and convert values into JSON-serializable primitives."""
    cleaned: dict[str, Any] = {}
    for key, val in params.items():
        short_key = key.replace("classifier__", "")
        if isinstance(val, (str, int, float, bool)) or val is None:
            cleaned[short_key] = val
        else:
            cleaned[short_key] = str(val)
    return cleaned


def _dummy_grid_preview(space: dict[str, list[Any]]) -> int:
    return sum(1 for _ in itertools.product(*space.values())) if space else 1
