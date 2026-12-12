from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.data import DEFAULT_FEATURES_CONFIG_PATH, load_features_config
from ml.features import (
    DEFAULT_ADDON_COLUMNS,
    DEFAULT_ENGINEERED_CATEGORICAL,
    DEFAULT_ENGINEERED_NUMERIC,
    DEFAULT_RAW_CATEGORICAL,
    DEFAULT_RAW_NUMERIC,
    TelcoFeatureEngineer,
    normalize_to_canonical_df,
)


def split_features_target_and_ids(
    df: pd.DataFrame,
    features_config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.Series | None, pd.Series | None, pd.DataFrame]:
    """Separate model inputs X from target y, customer IDs, and protected group columns.

    Ensures customerID, gender, SeniorCitizen, Churn, and post-outcome fields are excluded from X.
    """
    cfg = features_config or load_features_config(DEFAULT_FEATURES_CONFIG_PATH)
    canonical = normalize_to_canonical_df(df)

    id_col = str(cfg.get("id_column", "customerID"))
    target_col = str(cfg.get("target_column", "Churn"))
    excluded = set(cfg.get("excluded_features", ["customerID", "gender", "SeniorCitizen"]))
    post_outcome = set(cfg.get("post_outcome_exclusions", []))
    group_cols = [c for c in cfg.get("group_check_columns", ["gender", "SeniorCitizen"]) if c in canonical.columns]

    customer_ids = canonical[id_col].copy() if id_col in canonical.columns else None
    group_df = canonical[group_cols].copy() if group_cols else pd.DataFrame(index=canonical.index)

    y: pd.Series | None = None
    if target_col in canonical.columns:
        raw_target = canonical[target_col]
        if pd.api.types.is_bool_dtype(raw_target):
            y = raw_target.astype(int)
        else:
            mapped = raw_target.map({"Yes": 1, "No": 0, True: 1, False: 0})
            y = mapped.astype("Int64")

    drop_cols = excluded | post_outcome | {id_col, target_col}
    feature_cols = [col for col in canonical.columns if col not in drop_cols]
    X = canonical[feature_cols].copy()
    return X, y, customer_ids, group_df


def build_preprocessing_pipeline(
    features_config: dict[str, Any] | None = None,
    config_path: Path = DEFAULT_FEATURES_CONFIG_PATH,
) -> Pipeline:
    """Build reusable sklearn Pipeline combining feature engineering and ColumnTransformer."""
    cfg = features_config or (
        load_features_config(config_path) if config_path.is_file() else {}
    )
    raw_numeric = list(cfg.get("numeric_features", DEFAULT_RAW_NUMERIC))
    raw_categorical = list(cfg.get("categorical_features", DEFAULT_RAW_CATEGORICAL))
    eng_numeric = list(cfg.get("engineered_numeric_features", DEFAULT_ENGINEERED_NUMERIC))
    eng_categorical = list(
        cfg.get("engineered_categorical_features", DEFAULT_ENGINEERED_CATEGORICAL)
    )
    addon_cols = list(cfg.get("addon_columns", DEFAULT_ADDON_COLUMNS))

    all_numeric = raw_numeric + eng_numeric
    all_categorical = raw_categorical + eng_categorical

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, all_numeric),
            ("cat", categorical_transformer, all_categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            (
                "feature_engineer",
                TelcoFeatureEngineer(
                    raw_numeric_features=raw_numeric,
                    raw_categorical_features=raw_categorical,
                    addon_columns=addon_cols,
                ),
            ),
            ("column_transformer", column_transformer),
        ]
    )


def get_transformed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Return output feature names from a fitted preprocessing Pipeline."""
    ct: ColumnTransformer = fitted_pipeline.named_steps["column_transformer"]
    return [str(name) for name in ct.get_feature_names_out()]
