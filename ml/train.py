from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data import (  # noqa: E402
    DEFAULT_FEATURES_CONFIG_PATH,
    compute_file_sha256,
    load_and_validate_csv,
    load_features_config,
)
from ml.evaluate import evaluate_group_metrics, evaluate_probabilities, find_optimal_f1_threshold  # noqa: E402
from ml.models import (  # noqa: E402
    DEFAULT_TRAINING_CONFIG_PATH,
    MODEL_COMPLEXITY_ORDER,
    MODEL_DISPLAY_NAMES,
    build_estimator_and_search_space,
    count_grid_combinations,
    load_training_config,
    sanitize_params,
)
from ml.predict import compute_artifact_sha256  # noqa: E402
from ml.preprocess import build_preprocessing_pipeline, split_features_target_and_ids  # noqa: E402


def _compute_baseline_stats(X_train: pd.DataFrame, oof_probs: np.ndarray) -> dict[str, Any]:
    """Capture training input and OOF score distributions for Phase 7 drift monitoring."""
    numeric_stats: dict[str, Any] = {}
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        if col in X_train.columns:
            vals = pd.to_numeric(X_train[col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) > 0:
                quantiles = np.unique(np.quantile(vals, np.linspace(0, 1, 11)))
                if len(quantiles) >= 2:
                    counts, edges = np.histogram(vals, bins=quantiles)
                    numeric_stats[col] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "edges": [round(float(e), 4) for e in edges],
                        "proportions": [round(float(c / len(vals)), 6) for c in counts],
                    }

    categorical_stats: dict[str, dict[str, float]] = {}
    for col in ("Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"):
        if col in X_train.columns:
            vc = X_train[col].astype(str).value_counts(normalize=True)
            categorical_stats[col] = {str(k): round(float(v), 6) for k, v in vc.items()}

    score_counts, score_edges = np.histogram(oof_probs, bins=np.linspace(0.0, 1.0, 11))
    return {
        "sample_size": int(len(X_train)),
        "numeric": numeric_stats,
        "categorical": categorical_stats,
        "score_distribution": {
            "edges": [round(float(e), 4) for e in score_edges],
            "proportions": [round(float(c / max(len(oof_probs), 1)), 6) for c in score_counts],
        },
    }


def _select_best_model_from_cv(
    candidate_results: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Select best model strictly from cross-validation and OOF metrics (never test data).

    Criteria:
    1. Highest 5-fold CV mean PR-AUC (primary metric for imbalanced churn).
    2. Within 1 standard deviation of the top CV PR-AUC, prefer the simpler model
       (complexity order: LR < RF < LightGBM < XGBoost) unless a more complex model
       meaningfully improves OOF Brier score and churn-class recall.
    """
    best_by_pr = max(
        candidate_results.items(),
        key=lambda item: (
            item[1]["cv_metrics"]["pr_auc_mean"],
            -item[1]["oof_metrics"]["brier_score"],
            item[1]["oof_metrics"]["recall"],
        ),
    )
    top_key, top_data = best_by_pr
    top_pr = top_data["cv_metrics"]["pr_auc_mean"]
    top_std = top_data["cv_metrics"]["pr_auc_std"]
    tolerance = top_pr - top_std

    within_one_std = [
        (key, data)
        for key, data in candidate_results.items()
        if data["cv_metrics"]["pr_auc_mean"] >= tolerance
    ]
    within_one_std.sort(
        key=lambda item: (
            MODEL_COMPLEXITY_ORDER[item[0]],
            -item[1]["cv_metrics"]["pr_auc_mean"],
            item[1]["oof_metrics"]["brier_score"],
        )
    )
    chosen_key, chosen_data = within_one_std[0]
    chosen_name = MODEL_DISPLAY_NAMES[chosen_key]
    top_name = MODEL_DISPLAY_NAMES[top_key]

    if chosen_key == top_key:
        reason = (
            f"Selected {chosen_name} because it achieved the highest 5-fold CV PR-AUC "
            f"({chosen_data['cv_metrics']['pr_auc_mean']:.4f} ± "
            f"{chosen_data['cv_metrics']['pr_auc_std']:.4f}) with OOF churn recall "
            f"{chosen_data['oof_metrics']['recall']:.4f} and OOF Brier score "
            f"{chosen_data['oof_metrics']['brier_score']:.4f}."
        )
    else:
        reason = (
            f"Selected {chosen_name} under the 1-standard-deviation simplicity rule: its 5-fold CV PR-AUC "
            f"({chosen_data['cv_metrics']['pr_auc_mean']:.4f} ± {chosen_data['cv_metrics']['pr_auc_std']:.4f}) "
            f"is within 1 std of {top_name} ({top_pr:.4f} ± {top_std:.4f}), while offering lower complexity, "
            f"OOF churn recall {chosen_data['oof_metrics']['recall']:.4f}, and OOF Brier score "
            f"{chosen_data['oof_metrics']['brier_score']:.4f}."
        )
    return chosen_key, reason


def train_and_compare_models(
    df: pd.DataFrame,
    features_config: dict[str, Any] | None = None,
    training_config: dict[str, Any] | None = None,
    artifact_root: Path = Path("artifacts"),
    dataset_sha256: str = "",
    version_prefix: str | None = None,
    n_iter_override: int | None = None,
    cv_folds_override: int | None = None,
    model_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Run leak-free split, CV tuning, calibration, selection, evaluation, and artifact export."""
    feat_cfg = features_config or load_features_config(DEFAULT_FEATURES_CONFIG_PATH)
    train_cfg = training_config or load_training_config(DEFAULT_TRAINING_CONFIG_PATH)

    seed = int(train_cfg.get("random_seed", 42))
    test_size = float(train_cfg.get("test_size", 0.20))
    cv_folds = int(cv_folds_override or train_cfg.get("cv_folds", 5))
    n_iter_cfg = int(n_iter_override or train_cfg.get("n_iter_search", 20))
    cal_method = str(train_cfg.get("calibration_method", "sigmoid"))
    cal_cv = int(
        min(cv_folds, int(train_cfg.get("calibration_cv", cv_folds)))
        if cv_folds_override
        else train_cfg.get("calibration_cv", cv_folds)
    )

    X, y, customer_ids, group_df = split_features_target_and_ids(df, feat_cfg)
    if y is None:
        raise ValueError("Target column Churn is required for model training.")

    labeled_mask = y.notna()
    X = X.loc[labeled_mask].reset_index(drop=True)
    y_int = y.loc[labeled_mask].astype(int).reset_index(drop=True)
    ids_series = (
        customer_ids.loc[labeled_mask].reset_index(drop=True)
        if customer_ids is not None
        else pd.Series([f"row-{i}" for i in range(len(X))])
    )
    group_reset = group_df.loc[labeled_mask].reset_index(drop=True)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
        _group_train,
        group_test,
    ) = train_test_split(
        X,
        y_int,
        ids_series,
        group_reset,
        test_size=test_size,
        random_state=seed,
        stratify=y_int,
    )

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    # Majority-class reference baseline
    dummy_pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessing_pipeline(feat_cfg)),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]
    )
    dummy_cv = cross_validate(
        dummy_pipe,
        X_train,
        y_train,
        cv=skf,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "accuracy": "accuracy"},
    )
    dummy_pipe.fit(X_train, y_train)
    dummy_test_probs = dummy_pipe.predict_proba(X_test)[:, 1]
    majority_baseline = {
        "name": "Majority Baseline",
        "cv_pr_auc_mean": round(float(np.mean(dummy_cv["test_pr_auc"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(dummy_cv["test_roc_auc"])), 4),
        "test_metrics": evaluate_probabilities(y_test, dummy_test_probs, threshold=0.5),
    }

    keys_to_run = list(
        model_keys or ["logistic_regression", "random_forest", "xgboost", "lightgbm"]
    )
    stamp = version_prefix or datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")

    candidate_results: dict[str, dict[str, Any]] = {}
    fitted_artifacts: dict[str, dict[str, Any]] = {}

    for model_key in keys_to_run:
        print(f"[ml.train] Tuning and calibrating {model_key}...", file=sys.stderr, flush=True)
        started = time.perf_counter()
        estimator, param_space = build_estimator_and_search_space(
            model_key=model_key,
            y_train=y_train,
            training_config=train_cfg,
            random_seed=seed,
        )
        base_pipe = Pipeline(
            steps=[
                ("preprocess", build_preprocessing_pipeline(feat_cfg)),
                ("classifier", estimator),
            ]
        )

        n_combos = count_grid_combinations(param_space)
        n_iter = max(1, min(n_iter_cfg, n_combos))
        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=param_space,
            n_iter=n_iter,
            scoring="average_precision",
            cv=skf,
            random_state=seed,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        tuned_uncalibrated = search.best_estimator_

        cv_scores = cross_validate(
            clone(tuned_uncalibrated),
            X_train,
            y_train,
            cv=skf,
            scoring={
                "pr_auc": "average_precision",
                "roc_auc": "roc_auc",
                "recall": "recall",
                "precision": "precision",
                "f1": "f1",
                "neg_brier": "neg_brier_score",
            },
            n_jobs=1,
        )

        calibrated = CalibratedClassifierCV(
            estimator=clone(tuned_uncalibrated),
            method=cal_method,
            cv=cal_cv,
            ensemble=False,
        )
        oof_probs = cross_val_predict(
            calibrated,
            X_train,
            y_train,
            cv=skf,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        chosen_threshold = find_optimal_f1_threshold(y_train, oof_probs)
        oof_eval = evaluate_probabilities(y_train, oof_probs, threshold=chosen_threshold)

        calibrated.fit(X_train, y_train)
        fitted_base = clone(tuned_uncalibrated).fit(X_train, y_train)
        elapsed_sec = round(time.perf_counter() - started, 2)
        print(f"[ml.train] Finished {model_key} in {elapsed_sec}s", file=sys.stderr, flush=True)

        cv_metrics = {
            "pr_auc_mean": round(float(np.mean(cv_scores["test_pr_auc"])), 4),
            "pr_auc_std": round(float(np.std(cv_scores["test_pr_auc"])), 4),
            "roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "recall_mean": round(float(np.mean(cv_scores["test_recall"])), 4),
            "recall_std": round(float(np.std(cv_scores["test_recall"])), 4),
            "precision_mean": round(float(np.mean(cv_scores["test_precision"])), 4),
            "precision_std": round(float(np.std(cv_scores["test_precision"])), 4),
            "f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
            "brier_mean": round(float(-np.mean(cv_scores["test_neg_brier"])), 4),
            "brier_std": round(float(np.std(-cv_scores["test_neg_brier"])), 4),
        }

        candidate_results[model_key] = {
            "model_key": model_key,
            "name": MODEL_DISPLAY_NAMES[model_key],
            "version": f"{stamp}_{model_key}",
            "best_params": sanitize_params(search.best_params_),
            "threshold": chosen_threshold,
            "training_seconds": elapsed_sec,
            "cv_metrics": cv_metrics,
            "oof_metrics": {
                "pr_auc": oof_eval["pr_auc"],
                "roc_auc": oof_eval["roc_auc"],
                "brier_score": oof_eval["brier_score"],
                "accuracy": oof_eval["accuracy"],
                "precision": oof_eval["precision"],
                "recall": oof_eval["recall"],
                "f1": oof_eval["f1"],
            },
        }
        fitted_artifacts[model_key] = {
            "calibrated_pipeline": calibrated,
            "base_pipeline": fitted_base,
            "oof_probs": oof_probs,
        }

    selected_key, selection_reason = _select_best_model_from_cv(candidate_results)

    # Evaluate once on the locked held-out test set AFTER selection
    comparison_table: list[dict[str, Any]] = []
    for model_key in keys_to_run:
        res = candidate_results[model_key]
        cal_pipe = fitted_artifacts[model_key]["calibrated_pipeline"]
        test_probs = cal_pipe.predict_proba(X_test)[:, 1]
        test_eval = evaluate_probabilities(y_test, test_probs, threshold=res["threshold"])
        group_eval = evaluate_group_metrics(
            y_test, test_probs, threshold=res["threshold"], group_df=group_test
        )
        res["test_metrics"] = test_eval
        res["group_metrics"] = group_eval
        res["is_selected"] = model_key == selected_key
        fitted_artifacts[model_key]["test_probs"] = test_probs

        comparison_table.append(
            {
                "model_key": model_key,
                "name": res["name"],
                "version": res["version"],
                "is_selected": res["is_selected"],
                "threshold": res["threshold"],
                "training_seconds": res["training_seconds"],
                "cv_pr_auc_mean": res["cv_metrics"]["pr_auc_mean"],
                "cv_pr_auc_std": res["cv_metrics"]["pr_auc_std"],
                "cv_roc_auc_mean": res["cv_metrics"]["roc_auc_mean"],
                "cv_roc_auc_std": res["cv_metrics"]["roc_auc_std"],
                "cv_recall_mean": res["cv_metrics"]["recall_mean"],
                "cv_f1_mean": res["cv_metrics"]["f1_mean"],
                "test_accuracy": test_eval["accuracy"],
                "test_precision": test_eval["precision"],
                "test_recall": test_eval["recall"],
                "test_f1": test_eval["f1"],
                "test_roc_auc": test_eval["roc_auc"],
                "test_pr_auc": test_eval["pr_auc"],
                "test_brier_score": test_eval["brier_score"],
            }
        )

    # Save versioned artifacts for every trained model
    artifact_root.mkdir(parents=True, exist_ok=True)
    saved_models: list[dict[str, Any]] = []
    for model_key in keys_to_run:
        res = candidate_results[model_key]
        version = res["version"]
        version_dir = artifact_root / version
        version_dir.mkdir(parents=True, exist_ok=True)

        pipeline_path = version_dir / "pipeline.joblib"
        base_path = version_dir / "base_estimator.joblib"
        joblib.dump(fitted_artifacts[model_key]["calibrated_pipeline"], pipeline_path)
        joblib.dump(fitted_artifacts[model_key]["base_pipeline"], base_path)
        artifact_sha256 = compute_artifact_sha256(pipeline_path)

        oof_df = pd.DataFrame(
            {
                "customer_id": ids_train.astype(str),
                "y_true": y_train.astype(int),
                "probability": np.round(fitted_artifacts[model_key]["oof_probs"], 6),
            }
        )
        test_df = pd.DataFrame(
            {
                "customer_id": ids_test.astype(str),
                "y_true": y_test.astype(int),
                "probability": np.round(fitted_artifacts[model_key]["test_probs"], 6),
            }
        )
        oof_df.to_parquet(version_dir / "oof_predictions.parquet", index=False)
        test_df.to_parquet(version_dir / "test_predictions.parquet", index=False)

        baseline_stats = _compute_baseline_stats(
            X_train, fitted_artifacts[model_key]["oof_probs"]
        )
        (version_dir / "baseline_stats.json").write_text(
            json.dumps(baseline_stats, indent=2), encoding="utf-8"
        )

        metrics_payload = {
            "version": version,
            "model_key": model_key,
            "name": res["name"],
            "is_selected": res["is_selected"],
            "selection_reason": selection_reason,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "cv_folds": cv_folds,
            "training_seconds": res["training_seconds"],
            "threshold": res["threshold"],
            "cv_metrics": res["cv_metrics"],
            "oof_metrics": res["oof_metrics"],
            "test_metrics": res["test_metrics"],
            "group_metrics": res["group_metrics"],
            "majority_baseline": majority_baseline,
            "comparison_table": comparison_table,
        }
        (version_dir / "metrics.json").write_text(
            json.dumps(metrics_payload, indent=2), encoding="utf-8"
        )

        metadata_payload = {
            "version": version,
            "name": res["name"],
            "algorithm": model_key,
            "artifact_path": pipeline_path.as_posix(),
            "artifact_sha256": artifact_sha256,
            "dataset_sha256": dataset_sha256,
            "params": res["best_params"],
            "threshold": res["threshold"],
            "output_space": "probability",
            "calibration_method": cal_method,
            "feature_columns": list(X.columns),
            "excluded_from_model": list(
                feat_cfg.get("excluded_features", ["customerID", "gender", "SeniorCitizen"])
            ),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (version_dir / "metadata.json").write_text(
            json.dumps(metadata_payload, indent=2), encoding="utf-8"
        )

        saved_models.append(
            {
                "version": version,
                "model_key": model_key,
                "name": res["name"],
                "artifact_path": pipeline_path.as_posix(),
                "artifact_sha256": artifact_sha256,
                "dataset_sha256": dataset_sha256,
                "params": res["best_params"],
                "metrics": metrics_payload,
                "threshold": res["threshold"],
                "output_space": "probability",
                "is_active": res["is_selected"],
            }
        )

    return {
        "selected_model_key": selected_key,
        "selected_version": candidate_results[selected_key]["version"],
        "selection_reason": selection_reason,
        "majority_baseline": majority_baseline,
        "comparison_table": comparison_table,
        "models": saved_models,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_training_seconds": round(
            sum(m["training_seconds"] for m in comparison_table), 2
        ),
    }


def _register_models_in_db(saved_models: list[dict[str, Any]]) -> None:
    """Persist trained model versions into model_versions and activate the selected one."""
    from sqlalchemy import update

    from backend.app.db.base import Base
    from backend.app.db.models import ModelVersion
    from backend.app.db.session import SessionLocal, engine

    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        db.execute(update(ModelVersion).values(is_active=False))
        for item in saved_models:
            db.add(
                ModelVersion(
                    name=item["name"],
                    algorithm=item["model_key"],
                    version=item["version"],
                    artifact_path=item["artifact_path"],
                    artifact_sha256=item["artifact_sha256"],
                    dataset_sha256=item["dataset_sha256"],
                    params=item["params"],
                    metrics=item["metrics"],
                    threshold=Decimal(str(item["threshold"])),
                    output_space=item["output_space"],
                    is_active=bool(item["is_active"]),
                )
            )
        db.commit()


def main() -> int:
    """CLI entrypoint to train, compare, calibrate, select, and register churn models."""
    from backend.app.core.config import get_settings
    from backend.app.db.session import SessionLocal
    from backend.app.repositories import customer_repository

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train and compare churn prediction models.")
    parser.add_argument("--source", choices=["db", "csv"], default="db")
    parser.add_argument("--csv", type=Path, default=settings.data_path)
    parser.add_argument("--artifacts-dir", type=Path, default=settings.model_dir)
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()

    dataset_sha256 = ""
    if args.source == "db":
        with SessionLocal() as db:
            df = customer_repository.fetch_all_customers_df(db)
            meta = customer_repository.get_app_setting(db, "dataset_metadata") or {}
            dataset_sha256 = str(meta.get("sha256", ""))
        if df.empty:
            raise SystemExit("Database customers table is empty. Run backend/scripts/ingest.py first.")
    else:
        ingested = load_and_validate_csv(args.csv)
        df = pd.DataFrame(ingested.records)
        dataset_sha256 = compute_file_sha256(args.csv)

    summary = train_and_compare_models(
        df=df,
        artifact_root=args.artifacts_dir,
        dataset_sha256=dataset_sha256,
    )
    if not args.no_register:
        _register_models_in_db(summary["models"])

    printable = {
        "selected_model_key": summary["selected_model_key"],
        "selected_version": summary["selected_version"],
        "selection_reason": summary["selection_reason"],
        "train_rows": summary["train_rows"],
        "test_rows": summary["test_rows"],
        "total_training_seconds": summary["total_training_seconds"],
        "majority_baseline": {
            "cv_pr_auc_mean": summary["majority_baseline"]["cv_pr_auc_mean"],
            "test_accuracy": summary["majority_baseline"]["test_metrics"]["accuracy"],
            "test_pr_auc": summary["majority_baseline"]["test_metrics"]["pr_auc"],
            "test_recall": summary["majority_baseline"]["test_metrics"]["recall"],
        },
        "comparison_table": summary["comparison_table"],
    }
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
