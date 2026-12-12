from __future__ import annotations

import math
from typing import Any
from uuid import UUID

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.db.models import Customer, Prediction, RetentionRule
from backend.app.repositories import (
    customer_repository,
    model_repository,
    prediction_repository,
    retention_repository,
)
from backend.app.services import dataset_service, prediction_service
from ml.predict import assign_risk_band
from ml.recommend import (
    ADVISORY_DISCLAIMER,
    RISK_CATEGORY_LABELS,
    compute_addon_count,
    evaluate_customer_recommendations,
    load_rules_metadata,
    validate_status_transition,
)


def _merge_rules_with_metadata(
    db_rules: list[RetentionRule],
    settings: Settings,
) -> list[dict[str, Any]]:
    meta_by_code = load_rules_metadata(settings.config_dir)
    merged: list[dict[str, Any]] = []
    for r in db_rules:
        meta = meta_by_code.get(r.code, {})
        merged.append(
            {
                "id": r.id,
                "code": r.code,
                "name": str(meta.get("name", r.code)),
                "driver": meta.get("driver"),
                "risk_bands": list(meta.get("risk_bands", ["medium", "high"])),
                "conditions": list(r.conditions or []),
                "action": r.action,
                "channel": r.channel,
                "priority": int(r.priority),
                "enabled": bool(r.enabled),
            }
        )
    return merged


def _ensure_rules_seeded(db: Session, settings: Settings) -> list[dict[str, Any]]:
    db_rules = retention_repository.list_retention_rules(db)
    if not db_rules:
        seed_rules = dataset_service._load_rules_config(settings.config_dir)
        if seed_rules:
            customer_repository.seed_retention_rules(db, seed_rules)
            db_rules = retention_repository.list_retention_rules(db)
    return _merge_rules_with_metadata(db_rules, settings)


def _compute_dataset_monthly_p75(db: Session, fallback_charges: list[float]) -> float:
    """Compute actual 75th percentile monthly charges from ingested customers."""
    all_customers = retention_repository.list_scored_customers_for_retention(
        db, include_historical_churned=True
    )
    if all_customers:
        series = pd.Series([float(c.monthly_charges) for c in all_customers])
        return round(float(series.quantile(0.75)), 4)
    if fallback_charges:
        return round(float(pd.Series(fallback_charges).quantile(0.75)), 4)
    return 0.0


def _prediction_and_customer_to_data(
    pred: Prediction,
    customer: Customer | None,
) -> dict[str, Any]:
    if customer is not None:
        return {
            "customer_id": customer.customer_id,
            "tenure": int(customer.tenure),
            "internet_service": customer.internet_service,
            "online_security": customer.online_security,
            "online_backup": customer.online_backup,
            "device_protection": customer.device_protection,
            "tech_support": customer.tech_support,
            "streaming_tv": customer.streaming_tv,
            "streaming_movies": customer.streaming_movies,
            "contract": customer.contract,
            "payment_method": customer.payment_method,
            "monthly_charges": float(customer.monthly_charges),
            "total_charges": (
                float(customer.total_charges) if customer.total_charges is not None else 0.0
            ),
        }

    raw = dict(pred.input or {})
    return {
        "customer_id": pred.customer_id or raw.get("customer_id"),
        "tenure": int(raw.get("tenure", 0)),
        "internet_service": str(raw.get("internet_service", "No")),
        "online_security": str(raw.get("online_security", "No")),
        "online_backup": str(raw.get("online_backup", "No")),
        "device_protection": str(raw.get("device_protection", "No")),
        "tech_support": str(raw.get("tech_support", "No")),
        "streaming_tv": str(raw.get("streaming_tv", "No")),
        "streaming_movies": str(raw.get("streaming_movies", "No")),
        "contract": str(raw.get("contract", "Month-to-month")),
        "payment_method": str(raw.get("payment_method", "Electronic check")),
        "monthly_charges": float(raw.get("monthly_charges", 0.0)),
        "total_charges": float(raw.get("total_charges") or 0.0),
    }


def get_risk_thresholds_payload(db: Session, settings: Settings) -> dict[str, float]:
    """Return configured Medium and High churn probability cut-offs."""
    medium_cutoff, high_cutoff = prediction_service._get_risk_cutoffs(
        db, settings.config_dir, settings=settings
    )
    return {"medium_cutoff": medium_cutoff, "high_cutoff": high_cutoff}


def update_risk_thresholds_payload(
    db: Session,
    settings: Settings,
    *,
    medium_cutoff: float,
    high_cutoff: float,
) -> dict[str, Any]:
    """Persist updated risk classification thresholds and sync scored prediction bands."""
    if medium_cutoff >= high_cutoff:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="medium_cutoff must be strictly less than high_cutoff.",
        )

    existing = customer_repository.get_app_setting(db, "platform_defaults") or {}
    merged = {
        **existing,
        "risk_bands": {
            "medium_cutoff": round(float(medium_cutoff), 4),
            "high_cutoff": round(float(high_cutoff), 4),
        },
    }
    customer_repository.upsert_app_setting(db, "platform_defaults", merged)

    # Note: Historical Prediction.risk_band records are preserved immutably;
    # retention queue endpoints classify dynamically using the updated cut-offs.
    return {"medium_cutoff": round(float(medium_cutoff), 4), "high_cutoff": round(float(high_cutoff), 4)}


def generate_and_persist_recommendations(
    db: Session,
    settings: Settings,
    *,
    prediction_id: UUID | None = None,
    include_historical_churned: bool = False,
) -> dict[str, Any]:
    """Evaluate active retention rules against real scored predictions and persist actions."""
    active_model = model_repository.get_active_model(db)
    if active_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No active churn prediction model is registered. Train and activate a model first.",
        )

    rules = _ensure_rules_seeded(db, settings)
    medium_cutoff, high_cutoff = prediction_service._get_risk_cutoffs(
        db, settings.config_dir, settings=settings
    )

    target_pairs: list[tuple[Prediction, Customer | None]] = []
    if prediction_id is not None:
        pred = db.get(Prediction, prediction_id)
        if pred is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Prediction '{prediction_id}' was not found.",
            )
        cust = (
            customer_repository.get_customer_by_id(db, pred.customer_id)
            if pred.customer_id
            else None
        )
        target_pairs = [(pred, cust)]
    else:
        customers = retention_repository.list_scored_customers_for_retention(
            db, include_historical_churned=include_historical_churned
        )
        if not customers:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No eligible customer records exist in the database. Ingest the dataset first.",
            )
        cust_ids = [c.customer_id for c in customers]
        preds_by_cid: dict[str, Prediction] = {}
        for start in range(0, len(cust_ids), 500):
            preds_by_cid.update(
                prediction_repository.get_latest_predictions_by_customer_ids(
                    db, cust_ids[start : start + 500]
                )
            )
        if not preds_by_cid:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No scored predictions found for active customers. Score customers before generating retention recommendations.",
            )
        for cust in customers:
            p = preds_by_cid.get(cust.customer_id)
            if p is not None:
                target_pairs.append((p, cust))

    monthly_values = [
        _prediction_and_customer_to_data(p, c)["monthly_charges"] for p, c in target_pairs
    ]
    monthly_p75 = _compute_dataset_monthly_p75(db, monthly_values)

    pred_ids = [p.id for p, _ in target_pairs]
    cids = [c.customer_id for _, c in target_pairs if c is not None]
    segments_map = retention_repository.get_active_customer_segments_map(db, cids)
    shap_map = retention_repository.get_cached_explanations_map(db, pred_ids)

    to_save: list[dict[str, Any]] = []
    eligible_count = 0
    low_skipped = 0

    for pred, cust in target_pairs:
        cdata = _prediction_and_customer_to_data(pred, cust)
        cid = cdata.get("customer_id")
        seg_name = segments_map[cid][1] if cid and cid in segments_map else None
        shap_contribs = shap_map.get(pred.id)
        prob = float(pred.probability)

        evaluated = evaluate_customer_recommendations(
            customer_data=cdata,
            probability=prob,
            rules=rules,
            monthly_p75=monthly_p75,
            medium_cutoff=medium_cutoff,
            high_cutoff=high_cutoff,
            segment_name=seg_name,
            shap_contributions=shap_contribs,
            max_actions=3,
        )

        if evaluated["risk_band"] == "low":
            low_skipped += 1
            continue

        eligible_count += 1
        for action_item in evaluated["recommendations"]:
            to_save.append(
                {
                    "prediction_id": pred.id,
                    "rule_id": action_item["rule_id"],
                    "action_snapshot": action_item["action"],
                    "reason": action_item["reason"],
                }
            )

    created, _ = retention_repository.save_generated_recommendations(
        db,
        items=to_save,
        prediction_ids_to_refresh=pred_ids,
    )

    return {
        "evaluated_predictions": len(target_pairs),
        "eligible_risk_predictions": eligible_count,
        "recommendations_created": created,
        "low_risk_skipped": low_skipped,
        "thresholds": {"medium_cutoff": medium_cutoff, "high_cutoff": high_cutoff},
        "disclaimer": ADVISORY_DISCLAIMER,
    }


def get_retention_queue_payload(
    db: Session,
    settings: Settings,
    *,
    risk_band: str | None = None,
    status_filter: str | None = None,
    channel: str | None = None,
    rule_code: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 25,
) -> dict[str, Any]:
    """Build prioritized retention work queue ordered by probability x monthly_charges."""
    medium_cutoff, high_cutoff = prediction_service._get_risk_cutoffs(
        db, settings.config_dir, settings=settings
    )
    rules_meta = load_rules_metadata(settings.config_dir)
    rows = retention_repository.list_all_recommendations_with_context(db)

    cids = [pred.customer_id for _, _, pred, _ in rows if pred.customer_id]
    segments_map = retention_repository.get_active_customer_segments_map(db, list(set(cids)))

    enriched_actions: list[dict[str, Any]] = []
    for rec, rule, pred, cust in rows:
        cdata = _prediction_and_customer_to_data(pred, cust)
        prob = float(pred.probability)
        band = assign_risk_band(prob, medium_cutoff=medium_cutoff, high_cutoff=high_cutoff)
        mc = float(cdata["monthly_charges"])
        priority_score = round(prob * mc, 2)
        cid = cdata.get("customer_id")
        seg_name = segments_map[cid][1] if cid and cid in segments_map else None
        meta = rules_meta.get(rule.code, {})

        if risk_band and band != risk_band.lower():
            continue
        if status_filter and rec.status != status_filter.lower():
            continue
        if channel and rule.channel.lower() != channel.lower():
            continue
        if rule_code and rule.code.upper() != rule_code.upper():
            continue
        if search and (not cid or search.strip().lower() not in cid.lower()):
            continue

        enriched_actions.append(
            {
                "id": rec.id,
                "prediction_id": rec.prediction_id,
                "customer_id": cid,
                "rule_id": rule.id,
                "rule_code": rule.code,
                "rule_name": str(meta.get("name", rule.code)),
                "action": rec.action_snapshot,
                "channel": rule.channel,
                "rule_priority": int(rule.priority),
                "status": rec.status,
                "owner": rec.owner,
                "notes": rec.notes,
                "reason": rec.reason,
                "probability": round(prob, 4),
                "risk_band": band,
                "risk_label": RISK_CATEGORY_LABELS.get(band, band.title()),
                "monthly_charges": round(mc, 2),
                "priority_score": priority_score,
                "tenure": int(cdata["tenure"]),
                "contract": cdata["contract"],
                "internet_service": cdata["internet_service"],
                "payment_method": cdata["payment_method"],
                "addon_count": compute_addon_count(cdata),
                "segment_name": seg_name,
                "human_followup_recommended": band == "high",
                "created_at": rec.created_at,
                "updated_at": rec.updated_at,
            }
        )

    # Sort queue actions by customer revenue-at-risk priority descending, then rule priority ascending
    enriched_actions.sort(
        key=lambda item: (-item["priority_score"], str(item["customer_id"] or ""), item["rule_priority"])
    )

    # Group by prediction_id to build customer-level queue cards and avoid double-counting revenue
    groups_map: dict[UUID, dict[str, Any]] = {}
    rule_counts: dict[str, int] = {}
    status_counts: dict[str, int] = {}
    channel_counts: dict[str, int] = {}

    for act in enriched_actions:
        rule_key = f"{act['rule_code']} · {act['rule_name']}"
        rule_counts[rule_key] = rule_counts.get(rule_key, 0) + 1
        status_counts[act["status"]] = status_counts.get(act["status"], 0) + 1
        channel_counts[act["channel"]] = channel_counts.get(act["channel"], 0) + 1

        pid = act["prediction_id"]
        if pid not in groups_map:
            groups_map[pid] = {
                "customer_id": act["customer_id"],
                "prediction_id": pid,
                "probability": act["probability"],
                "risk_band": act["risk_band"],
                "risk_label": act["risk_label"],
                "monthly_charges": act["monthly_charges"],
                "priority_score": act["priority_score"],
                "tenure": act["tenure"],
                "contract": act["contract"],
                "internet_service": act["internet_service"],
                "payment_method": act["payment_method"],
                "addon_count": act["addon_count"],
                "segment_name": act["segment_name"],
                "human_followup_recommended": act["human_followup_recommended"],
                "actions": [],
            }
        groups_map[pid]["actions"].append(act)

    all_groups = sorted(
        groups_map.values(),
        key=lambda g: (-g["priority_score"], str(g["customer_id"] or "")),
    )

    high_count = sum(1 for g in all_groups if g["risk_band"] == "high")
    med_count = sum(1 for g in all_groups if g["risk_band"] == "medium")
    monthly_rev_in_scope = round(sum(float(g["monthly_charges"]) for g in all_groups), 2)

    total_groups = len(all_groups)
    total_pages = max(1, math.ceil(total_groups / page_size))
    offset = (page - 1) * page_size
    paged_groups = all_groups[offset : offset + page_size]
    paged_pred_ids = {g["prediction_id"] for g in paged_groups}
    paged_actions = [a for a in enriched_actions if a["prediction_id"] in paged_pred_ids]

    return {
        "queued_customers": total_groups,
        "total_actions": len(enriched_actions),
        "high_risk_customers": high_count,
        "medium_risk_customers": med_count,
        "monthly_revenue_in_scope": monthly_rev_in_scope,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "items": paged_actions,
        "customer_groups": paged_groups,
        "rule_counts": rule_counts,
        "status_counts": status_counts,
        "channel_counts": channel_counts,
        "thresholds": {"medium_cutoff": medium_cutoff, "high_cutoff": high_cutoff},
        "disclaimer": ADVISORY_DISCLAIMER,
    }


def get_customer_recommendations_payload(
    db: Session,
    settings: Settings,
    customer_id: str,
) -> dict[str, Any]:
    """Return risk classification and ranked retention recommendations for one customer."""
    active_model = model_repository.get_active_model(db)
    if active_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No active churn prediction model is registered. Train and activate a model first.",
        )

    cleaned = customer_id.strip()
    customer = customer_repository.get_customer_by_id(db, cleaned)
    if customer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer '{cleaned}' was not found.",
        )

    preds = prediction_repository.get_latest_predictions_by_customer_ids(db, [cleaned])
    pred = preds.get(cleaned)
    if pred is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer '{cleaned}' has not been scored yet. Run predictions before viewing recommendations.",
        )

    medium_cutoff, high_cutoff = prediction_service._get_risk_cutoffs(
        db, settings.config_dir, settings=settings
    )
    rules = _ensure_rules_seeded(db, settings)
    rules_meta = load_rules_metadata(settings.config_dir)

    cdata = _prediction_and_customer_to_data(pred, customer)
    seg_map = retention_repository.get_active_customer_segments_map(db, [cleaned])
    seg_name = seg_map[cleaned][1] if cleaned in seg_map else None
    shap_map = retention_repository.get_cached_explanations_map(db, [pred.id])
    shap_contribs = shap_map.get(pred.id)
    monthly_p75 = _compute_dataset_monthly_p75(db, [cdata["monthly_charges"]])

    evaluated = evaluate_customer_recommendations(
        customer_data=cdata,
        probability=float(pred.probability),
        rules=rules,
        monthly_p75=monthly_p75,
        medium_cutoff=medium_cutoff,
        high_cutoff=high_cutoff,
        segment_name=seg_name,
        shap_contributions=shap_contribs,
        max_actions=3,
    )

    stored = retention_repository.get_recommendations_for_prediction(db, pred.id)
    if not stored and evaluated["risk_band"] != "low" and evaluated["recommendations"]:
        # Auto-persist recommendations for this scored customer on inspection
        to_save = [
            {
                "prediction_id": pred.id,
                "rule_id": act["rule_id"],
                "action_snapshot": act["action"],
                "reason": act["reason"],
            }
            for act in evaluated["recommendations"]
        ]
        retention_repository.save_generated_recommendations(
            db, items=to_save, prediction_ids_to_refresh=[pred.id]
        )
        stored = retention_repository.get_recommendations_for_prediction(db, pred.id)

    actions: list[dict[str, Any]] = []
    for rec, rule in stored:
        meta = rules_meta.get(rule.code, {})
        actions.append(
            {
                "id": rec.id,
                "prediction_id": pred.id,
                "customer_id": cleaned,
                "rule_id": rule.id,
                "rule_code": rule.code,
                "rule_name": str(meta.get("name", rule.code)),
                "action": rec.action_snapshot,
                "channel": rule.channel,
                "rule_priority": int(rule.priority),
                "status": rec.status,
                "owner": rec.owner,
                "notes": rec.notes,
                "reason": rec.reason,
                "probability": round(float(pred.probability), 4),
                "risk_band": evaluated["risk_band"],
                "risk_label": evaluated["risk_label"],
                "monthly_charges": round(cdata["monthly_charges"], 2),
                "priority_score": evaluated["priority_score"],
                "tenure": cdata["tenure"],
                "contract": cdata["contract"],
                "internet_service": cdata["internet_service"],
                "payment_method": cdata["payment_method"],
                "addon_count": evaluated["addon_count"],
                "segment_name": seg_name,
                "human_followup_recommended": evaluated["human_followup_recommended"],
                "created_at": rec.created_at,
                "updated_at": rec.updated_at,
            }
        )

    return {
        "customer_id": cleaned,
        "prediction_id": pred.id,
        "probability": round(float(pred.probability), 4),
        "risk_band": evaluated["risk_band"],
        "risk_label": evaluated["risk_label"],
        "monthly_charges": round(cdata["monthly_charges"], 2),
        "priority_score": evaluated["priority_score"],
        "tenure": cdata["tenure"],
        "contract": cdata["contract"],
        "internet_service": cdata["internet_service"],
        "payment_method": cdata["payment_method"],
        "addon_count": evaluated["addon_count"],
        "segment_name": seg_name,
        "human_followup_recommended": evaluated["human_followup_recommended"],
        "top_positive_drivers": evaluated["top_positive_drivers"],
        "actions": actions,
        "thresholds": {"medium_cutoff": medium_cutoff, "high_cutoff": high_cutoff},
        "disclaimer": ADVISORY_DISCLAIMER,
    }


def update_recommendation_status(
    db: Session,
    settings: Settings,
    recommendation_id: UUID,
    *,
    new_status: str,
    owner: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Validate status transition and persist workflow updates on a recommendation."""
    rec = retention_repository.get_recommendation_by_id(db, recommendation_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Recommendation '{recommendation_id}' was not found.",
        )

    cleaned_status = new_status.strip().lower()
    try:
        validate_status_transition(rec.status, cleaned_status)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    rec.status = cleaned_status
    if owner is not None:
        rec.owner = owner.strip() or None
    if notes is not None:
        rec.notes = notes.strip() or None
    db.commit()
    db.refresh(rec)

    rule = db.get(RetentionRule, rec.rule_id)
    pred = db.get(Prediction, rec.prediction_id)
    cust = (
        customer_repository.get_customer_by_id(db, pred.customer_id)
        if pred and pred.customer_id
        else None
    )
    assert rule is not None and pred is not None

    medium_cutoff, high_cutoff = prediction_service._get_risk_cutoffs(
        db, settings.config_dir, settings=settings
    )
    cdata = _prediction_and_customer_to_data(pred, cust)
    prob = float(pred.probability)
    band = assign_risk_band(prob, medium_cutoff=medium_cutoff, high_cutoff=high_cutoff)
    mc = float(cdata["monthly_charges"])
    cid = cdata.get("customer_id")
    seg_map = retention_repository.get_active_customer_segments_map(db, [cid] if cid else [])
    seg_name = seg_map[cid][1] if cid and cid in seg_map else None
    meta = load_rules_metadata(settings.config_dir).get(rule.code, {})

    return {
        "id": rec.id,
        "prediction_id": rec.prediction_id,
        "customer_id": cid,
        "rule_id": rule.id,
        "rule_code": rule.code,
        "rule_name": str(meta.get("name", rule.code)),
        "action": rec.action_snapshot,
        "channel": rule.channel,
        "rule_priority": int(rule.priority),
        "status": rec.status,
        "owner": rec.owner,
        "notes": rec.notes,
        "reason": rec.reason,
        "probability": round(prob, 4),
        "risk_band": band,
        "risk_label": RISK_CATEGORY_LABELS.get(band, band.title()),
        "monthly_charges": round(mc, 2),
        "priority_score": round(prob * mc, 2),
        "tenure": int(cdata["tenure"]),
        "contract": cdata["contract"],
        "internet_service": cdata["internet_service"],
        "payment_method": cdata["payment_method"],
        "addon_count": compute_addon_count(cdata),
        "segment_name": seg_name,
        "human_followup_recommended": band == "high",
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
    }


def list_configured_rules_payload(db: Session, settings: Settings) -> dict[str, Any]:
    """Return seeded retention rules enriched with YAML labels and driver mappings."""
    merged = _ensure_rules_seeded(db, settings)
    return {"rules": merged}


def update_rule_toggle(
    db: Session,
    settings: Settings,
    rule_id: UUID,
    *,
    enabled: bool,
) -> dict[str, Any]:
    """Enable or disable a retention rule cleanly without deleting historical audit links."""
    rule = db.get(RetentionRule, rule_id)
    if rule is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Retention rule '{rule_id}' not found.",
        )
    rule.enabled = bool(enabled)
    db.commit()
    db.refresh(rule)
    return _merge_rules_with_metadata([rule], settings)[0]
