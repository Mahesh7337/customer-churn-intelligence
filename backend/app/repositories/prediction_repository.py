from __future__ import annotations

import math
import uuid
from datetime import date, datetime, time, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from backend.app.db.models import (
    Customer,
    Explanation,
    ModelVersion,
    Prediction,
    PredictionBatch,
    Recommendation,
    RetentionRule,
)
from backend.app.repositories.customer_repository import _apply_customer_filters


def create_prediction(
    db: Session,
    *,
    customer_id: str | None,
    model_version_id: uuid.UUID,
    batch_id: uuid.UUID | None,
    source: str,
    input_payload: dict[str, Any],
    probability: float,
    threshold: float,
    predicted_churn: bool,
    risk_band: str,
) -> Prediction:
    """Persist a single prediction row and return the refreshed ORM entity."""
    record = Prediction(
        customer_id=customer_id,
        model_version_id=model_version_id,
        batch_id=batch_id,
        source=source,
        input=input_payload,
        probability=Decimal(f"{probability:.5f}"),
        threshold=Decimal(f"{threshold:.4f}"),
        predicted_churn=predicted_churn,
        risk_band=risk_band,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def create_batch_with_predictions(
    db: Session,
    *,
    filename: str,
    total_rows: int,
    scored_rows: int,
    rejected_rows: int,
    errors: list[dict[str, Any]],
    model_version_id: uuid.UUID,
    prediction_items: list[dict[str, Any]],
) -> tuple[PredictionBatch, list[Prediction]]:
    """Persist a PredictionBatch and all scored Prediction rows atomically."""
    batch = PredictionBatch(
        filename=filename,
        total_rows=total_rows,
        scored_rows=scored_rows,
        rejected_rows=rejected_rows,
        errors=errors,
    )
    db.add(batch)
    db.flush()

    created_predictions: list[Prediction] = []
    for item in prediction_items:
        pred = Prediction(
            customer_id=item.get("customer_id"),
            model_version_id=model_version_id,
            batch_id=batch.id,
            source="batch",
            input=item["input"],
            probability=Decimal(f"{item['probability']:.5f}"),
            threshold=Decimal(f"{item['threshold']:.4f}"),
            predicted_churn=bool(item["predicted_churn"]),
            risk_band=str(item["risk_band"]),
        )
        db.add(pred)
        created_predictions.append(pred)

    db.commit()
    db.refresh(batch)
    for pred in created_predictions:
        db.refresh(pred)
    return batch, created_predictions


def bulk_insert_baseline_predictions(
    db: Session,
    *,
    model_version_id: uuid.UUID,
    items: list[dict[str, Any]],
) -> int:
    """Replace baseline predictions for a model version and insert fresh OOF/held-out scores."""
    db.query(Prediction).filter(
        Prediction.model_version_id == model_version_id,
        Prediction.source == "baseline",
    ).delete(synchronize_session=False)

    chunk_size = 500
    inserted = 0
    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        objs = [
            Prediction(
                customer_id=row["customer_id"],
                model_version_id=model_version_id,
                batch_id=None,
                source="baseline",
                input=row["input"],
                probability=Decimal(f"{row['probability']:.5f}"),
                threshold=Decimal(f"{row['threshold']:.4f}"),
                predicted_churn=bool(row["predicted_churn"]),
                risk_band=str(row["risk_band"]),
            )
            for row in chunk
        ]
        db.add_all(objs)
        inserted += len(objs)

    db.commit()
    return inserted


def get_latest_predictions_by_customer_ids(
    db: Session, customer_ids: list[str]
) -> dict[str, Prediction]:
    """Fetch the latest prediction per customer_id for a list of IDs."""
    if not customer_ids:
        return {}
    rows = db.scalars(
        select(Prediction)
        .where(Prediction.customer_id.in_(customer_ids))
        .order_by(desc(Prediction.created_at))
    ).all()
    latest: dict[str, Prediction] = {}
    for row in rows:
        if row.customer_id and row.customer_id not in latest:
            latest[row.customer_id] = row
    return latest


def get_active_customer_risk_summary(
    db: Session,
    *,
    contract: str | None = None,
    tenure_band: str | None = None,
    internet_service: str | None = None,
) -> dict[str, Any]:
    """Compute high-risk count, revenue at risk, risk split, and top 10 priority active customers."""
    stmt = _apply_customer_filters(
        select(
            Customer.customer_id,
            Customer.contract,
            Customer.tenure,
            Customer.internet_service,
            Customer.monthly_charges,
            Customer.churn,
        ),
        contract=contract,
        tenure_band=tenure_band,
        internet_service=internet_service,
    )
    customers = db.execute(stmt).all()
    active_customers = [c for c in customers if c.churn is False]
    if not active_customers:
        return {
            "high_risk_active_customers": None,
            "monthly_revenue_at_risk": None,
            "risk_split": [],
            "priority_customers": [],
            "scored_active_count": 0,
        }

    active_ids = [c.customer_id for c in active_customers]
    latest_preds: dict[str, Prediction] = {}
    chunk_size = 500
    for start in range(0, len(active_ids), chunk_size):
        chunk_ids = active_ids[start : start + chunk_size]
        latest_preds.update(get_latest_predictions_by_customer_ids(db, chunk_ids))

    if not latest_preds:
        return {
            "high_risk_active_customers": None,
            "monthly_revenue_at_risk": None,
            "risk_split": [],
            "priority_customers": [],
            "scored_active_count": 0,
        }

    band_counts = {"low": 0, "medium": 0, "high": 0}
    revenue_at_risk = 0.0
    scored_rows: list[dict[str, Any]] = []

    for cust in active_customers:
        pred = latest_preds.get(cust.customer_id)
        if pred is None:
            continue
        prob = float(pred.probability)
        mc = float(cust.monthly_charges)
        band = str(pred.risk_band).lower()
        if band in band_counts:
            band_counts[band] += 1
        expected_rev_risk = round(prob * mc, 2)
        revenue_at_risk += prob * mc
        scored_rows.append(
            {
                "customer_id": cust.customer_id,
                "contract": cust.contract,
                "tenure": int(cust.tenure),
                "internet_service": cust.internet_service,
                "monthly_charges": mc,
                "probability": round(prob, 4),
                "risk_band": band,
                "expected_revenue_at_risk": expected_rev_risk,
            }
        )

    scored_rows.sort(key=lambda r: r["expected_revenue_at_risk"], reverse=True)
    risk_split = [
        {"risk_band": "High", "count": band_counts["high"]},
        {"risk_band": "Medium", "count": band_counts["medium"]},
        {"risk_band": "Low", "count": band_counts["low"]},
    ]
    return {
        "high_risk_active_customers": band_counts["high"],
        "monthly_revenue_at_risk": round(revenue_at_risk, 2),
        "risk_split": risk_split,
        "priority_customers": scored_rows[:10],
        "scored_active_count": len(scored_rows),
    }


RISK_LABEL_MAP = {
    "high": "High Risk",
    "medium": "Medium Risk",
    "low": "Low Risk",
}


def query_prediction_history(
    db: Session,
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    risk_band: str | None = None,
    predicted_churn: bool | None = None,
    model_version: str | None = None,
    source: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 25,
    export_all: bool = False,
) -> dict[str, Any]:
    """Query stored Prediction records with SQL filtering, KPI summaries, charts, and paging."""
    stmt = (
        select(Prediction, ModelVersion)
        .join(ModelVersion, Prediction.model_version_id == ModelVersion.id)
        .order_by(desc(Prediction.created_at), desc(Prediction.id))
    )

    if date_from is not None:
        start_dt = datetime.combine(date_from, time.min, tzinfo=timezone.utc)
        stmt = stmt.where(Prediction.created_at >= start_dt)
    if date_to is not None:
        end_dt = datetime.combine(date_to, time.max, tzinfo=timezone.utc)
        stmt = stmt.where(Prediction.created_at <= end_dt)
    if risk_band:
        stmt = stmt.where(Prediction.risk_band == risk_band.strip().lower())
    if predicted_churn is not None:
        stmt = stmt.where(Prediction.predicted_churn.is_(predicted_churn))
    if model_version:
        stmt = stmt.where(ModelVersion.version == model_version.strip())
    if source:
        cleaned_src = source.strip().lower()
        if cleaned_src == "live":
            stmt = stmt.where(Prediction.source.in_(["single", "batch"]))
        else:
            stmt = stmt.where(Prediction.source == cleaned_src)
    if search and search.strip():
        q = f"%{search.strip()}%"
        stmt = stmt.where(Prediction.customer_id.ilike(q))

    matched_rows = list(
        db.execute(
            select(
                Prediction.id,
                Prediction.customer_id,
                Prediction.created_at,
                Prediction.probability,
                Prediction.threshold,
                Prediction.predicted_churn,
                Prediction.risk_band,
                Prediction.source,
                ModelVersion.version,
                ModelVersion.name,
            )
            .join(ModelVersion, Prediction.model_version_id == ModelVersion.id)
            .where(*stmt._where_criteria)
            .order_by(desc(Prediction.created_at), desc(Prediction.id))
        ).all()
    )
    total_predictions = len(matched_rows)

    high_cnt = 0
    med_cnt = 0
    low_cnt = 0
    prob_sum = 0.0
    daily_buckets: dict[str, dict[str, Any]] = {}
    hist_counts = [0] * 10

    for row in matched_rows:
        p = float(row.probability)
        prob_sum += p
        band = str(row.risk_band).lower()
        if band == "high":
            high_cnt += 1
        elif band == "medium":
            med_cnt += 1
        else:
            low_cnt += 1

        day_key = row.created_at.strftime("%Y-%m-%d")
        bucket = daily_buckets.setdefault(
            day_key, {"date": day_key, "total": 0, "high_risk": 0, "prob_sum": 0.0}
        )
        bucket["total"] += 1
        if band == "high":
            bucket["high_risk"] += 1
        bucket["prob_sum"] += p

        bin_idx = min(int(p * 10), 9)
        hist_counts[bin_idx] += 1

    avg_prob = round(prob_sum / total_predictions, 4) if total_predictions > 0 else None

    volume_over_time = [
        {
            "date": day,
            "total": vals["total"],
            "high_risk": vals["high_risk"],
            "avg_probability": round(vals["prob_sum"] / vals["total"], 4),
        }
        for day, vals in sorted(daily_buckets.items())
    ]

    risk_distribution = [
        {"risk_band": "High", "count": high_cnt},
        {"risk_band": "Medium", "count": med_cnt},
        {"risk_band": "Low", "count": low_cnt},
    ]

    probability_histogram = [
        {
            "bin_label": f"{i * 10}–{(i + 1) * 10}%",
            "count": hist_counts[i],
        }
        for i in range(10)
    ]

    available_versions = list(
        db.scalars(
            select(ModelVersion.version)
            .join(Prediction, Prediction.model_version_id == ModelVersion.id)
            .distinct()
            .order_by(asc(ModelVersion.version))
        ).all()
    )

    if export_all:
        selected_rows = matched_rows
        total_pages = 1
    else:
        total_pages = max(1, math.ceil(total_predictions / page_size))
        offset = (page - 1) * page_size
        selected_rows = matched_rows[offset : offset + page_size]

    items = [
        {
            "prediction_id": row.id,
            "customer_id": row.customer_id,
            "created_at": (
                row.created_at.replace(tzinfo=timezone.utc)
                if row.created_at.tzinfo is None
                else row.created_at
            ),
            "probability": round(float(row.probability), 5),
            "threshold": round(float(row.threshold), 4),
            "predicted_churn": bool(row.predicted_churn),
            "risk_band": str(row.risk_band).lower(),
            "risk_label": RISK_LABEL_MAP.get(str(row.risk_band).lower(), str(row.risk_band)),
            "model_version": row.version,
            "model_name": row.name,
            "source": row.source,
        }
        for row in selected_rows
    ]

    return {
        "summary": {
            "total_predictions": total_predictions,
            "high_risk_predictions": high_cnt,
            "medium_risk_predictions": med_cnt,
            "low_risk_predictions": low_cnt,
            "avg_probability": avg_prob,
        },
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "items": items,
        "available_model_versions": available_versions,
        "volume_over_time": volume_over_time,
        "risk_distribution": risk_distribution,
        "probability_histogram": probability_histogram,
    }


def get_prediction_detail_with_context(
    db: Session,
    prediction_id: uuid.UUID,
) -> dict[str, Any] | None:
    """Load one Prediction with ModelVersion, optional Customer, Explanation, and Recommendations."""
    row = db.execute(
        select(Prediction, ModelVersion)
        .join(ModelVersion, Prediction.model_version_id == ModelVersion.id)
        .where(Prediction.id == prediction_id)
    ).first()
    if row is None:
        return None
    pred, mv = row

    cust = (
        db.get(Customer, pred.customer_id)
        if pred.customer_id
        else None
    )
    explanation = db.get(Explanation, pred.id)
    rec_rows = list(
        db.execute(
            select(Recommendation, RetentionRule)
            .join(RetentionRule, Recommendation.rule_id == RetentionRule.id)
            .where(Recommendation.prediction_id == pred.id)
            .order_by(asc(RetentionRule.priority))
        ).all()
    )

    # Preserve exact input snapshot recorded at prediction time; fall back to Customer row only if absent
    customer_info: dict[str, Any] = dict(pred.input or {})
    if not customer_info and cust is not None:
        customer_info = {
            "customer_id": cust.customer_id,
            "tenure": int(cust.tenure),
            "contract": cust.contract,
            "internet_service": cust.internet_service,
            "payment_method": cust.payment_method,
            "monthly_charges": float(cust.monthly_charges),
            "total_charges": float(cust.total_charges) if cust.total_charges is not None else None,
            "online_security": cust.online_security,
            "tech_support": cust.tech_support,
            "paperless_billing": cust.paperless_billing,
        }

    shap_payload: dict[str, Any] | None = None
    if explanation is not None:
        contribs = list(explanation.contributions or [])
        shap_payload = {
            "base_value": float(explanation.base_value),
            "output_space": explanation.output_space,
            "top_increasing": [c for c in contribs if float(c.get("shap_value", 0)) > 0][:5],
            "top_decreasing": [c for c in contribs if float(c.get("shap_value", 0)) < 0][:5],
        }

    recommendations = [
        {
            "rule_code": rule.code,
            "action": rec.action_snapshot,
            "channel": rule.channel,
            "status": rec.status,
            "reason": rec.reason,
        }
        for rec, rule in rec_rows
    ]

    band = str(pred.risk_band).lower()
    created_ts = (
        pred.created_at.replace(tzinfo=timezone.utc)
        if pred.created_at.tzinfo is None
        else pred.created_at
    )
    return {
        "prediction_id": pred.id,
        "customer_id": pred.customer_id,
        "created_at": created_ts,
        "probability": round(float(pred.probability), 5),
        "threshold": round(float(pred.threshold), 4),
        "predicted_churn": bool(pred.predicted_churn),
        "risk_band": band,
        "risk_label": RISK_LABEL_MAP.get(band, band.title()),
        "model_version": mv.version,
        "model_name": mv.name,
        "source": pred.source,
        "customer_info": customer_info,
        "shap_explanation": shap_payload,
        "recommendations": recommendations,
    }


def get_prediction_monitoring_telemetry(
    db: Session,
    *,
    window_start: datetime | None = None,
) -> dict[str, Any]:
    """Compute prediction volumes, risk distributions, trends, and live sample inputs efficiently."""
    scalar_rows = list(
        db.execute(
            select(
                Prediction.probability,
                Prediction.risk_band,
                Prediction.source,
                Prediction.created_at,
                ModelVersion.version,
                ModelVersion.name,
            )
            .join(ModelVersion, Prediction.model_version_id == ModelVersion.id)
            .order_by(asc(Prediction.created_at))
        ).all()
    )

    total_preds = len(scalar_rows)
    live_count = 0
    baseline_count = 0
    prob_sum = 0.0
    band_counts = {"high": 0, "medium": 0, "low": 0}
    daily: dict[str, dict[str, Any]] = {}
    by_version: dict[str, dict[str, Any]] = {}

    for row in scalar_rows:
        p = float(row.probability)
        prob_sum += p
        band = str(row.risk_band).lower()
        if band in band_counts:
            band_counts[band] += 1

        if row.source in {"single", "batch"}:
            live_count += 1
        else:
            baseline_count += 1

        day_key = row.created_at.strftime("%Y-%m-%d")
        d = daily.setdefault(
            day_key,
            {"date": day_key, "total": 0, "high_risk": 0, "prob_sum": 0.0},
        )
        d["total"] += 1
        if band == "high":
            d["high_risk"] += 1
        d["prob_sum"] += p

        v_entry = by_version.setdefault(
            row.version,
            {"model_version": row.version, "model_name": row.name, "count": 0},
        )
        v_entry["count"] += 1

    # Fetch JSON inputs strictly for live single/batch predictions in the window
    live_stmt = (
        select(Prediction.input, Prediction.probability, Prediction.created_at)
        .where(Prediction.source.in_(["single", "batch"]))
        .order_by(asc(Prediction.created_at))
    )
    if window_start is not None:
        live_stmt = live_stmt.where(Prediction.created_at >= window_start)

    live_rows = list(db.execute(live_stmt).all())
    live_inputs = [dict(r.input or {}) for r in live_rows]
    live_probs = [float(r.probability) for r in live_rows]

    daily_trend = [
        {
            "date": day,
            "total": vals["total"],
            "high_risk": vals["high_risk"],
            "high_risk_pct": round((vals["high_risk"] / vals["total"]) * 100.0, 2),
            "avg_probability": round(vals["prob_sum"] / vals["total"], 4),
        }
        for day, vals in sorted(daily.items())
    ]

    return {
        "total_predictions": total_preds,
        "live_predictions_count": live_count,
        "baseline_predictions_count": baseline_count,
        "avg_probability": round(prob_sum / total_preds, 4) if total_preds > 0 else None,
        "risk_distribution": [
            {"risk_band": "High", "count": band_counts["high"]},
            {"risk_band": "Medium", "count": band_counts["medium"]},
            {"risk_band": "Low", "count": band_counts["low"]},
        ],
        "daily_trend": daily_trend,
        "volume_by_model_version": list(by_version.values()),
        "live_inputs": live_inputs,
        "live_probabilities": live_probs,
    }
