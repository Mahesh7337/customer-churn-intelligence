from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ml.predict import assign_risk_band

ADVISORY_DISCLAIMER = (
    "Advisory suggestions based on configured rules, customer profile, and model risk scores. "
    "Nothing here proves an action reduces churn."
)

RISK_CATEGORY_LABELS = {
    "low": "Low Risk",
    "medium": "Medium Risk",
    "high": "High Risk",
}

ALLOWED_RECOMMENDATION_STATUSES = (
    "new",
    "accepted",
    "dismissed",
    "contacted",
    "retained",
    "churned",
)

VALID_STATUS_TRANSITIONS: dict[str, set[str]] = {
    "new": {"new", "accepted", "dismissed", "contacted"},
    "accepted": {"accepted", "contacted", "dismissed", "retained", "churned"},
    "contacted": {"contacted", "retained", "churned", "dismissed"},
    "dismissed": {"dismissed", "new", "accepted"},
    "retained": {"retained", "contacted", "churned"},
    "churned": {"churned", "contacted", "retained"},
}

ADDON_FIELDS = (
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
)

# Maps SHAP explanation feature keys (raw and engineered) to rule driver identifiers.
SHAP_FEATURE_TO_DRIVER: dict[str, str] = {
    "Contract": "contract",
    "contract": "contract",
    "contract_months": "contract",
    "is_month_to_month": "contract",
    "tenure": "tenure",
    "tenure_group": "tenure",
    "TechSupport": "tech_support",
    "tech_support": "tech_support",
    "OnlineSecurity": "online_security",
    "online_security": "online_security",
    "PaymentMethod": "payment_method",
    "payment_method": "payment_method",
    "is_electronic_check": "payment_method",
    "is_auto_pay": "payment_method",
    "InternetService": "internet_service",
    "internet_service": "internet_service",
    "has_internet": "internet_service",
    "MonthlyCharges": "monthly_charges",
    "monthly_charges": "monthly_charges",
    "avg_monthly_spend": "monthly_charges",
    "charges_per_service": "monthly_charges",
    "TotalCharges": "total_charges",
    "total_charges": "total_charges",
    "addon_count": "addon_count",
}


def validate_status_transition(current_status: str, new_status: str) -> None:
    """Validate allowed retention action workflow status transitions."""
    if new_status not in VALID_STATUS_TRANSITIONS:
        raise ValueError(
            f"Invalid recommendation status '{new_status}'. "
            f"Allowed: {', '.join(ALLOWED_RECOMMENDATION_STATUSES)}."
        )
    allowed_next = VALID_STATUS_TRANSITIONS.get(current_status, set())
    if new_status not in allowed_next:
        raise ValueError(
            f"Status transition '{current_status}' -> '{new_status}' is not allowed."
        )


def load_rules_metadata(config_dir: Path) -> dict[str, dict[str, Any]]:
    """Load declarative retention rule metadata keyed by rule code from rules.yaml."""
    rules_path = config_dir / "rules.yaml"
    if not rules_path.is_file():
        return {}
    with rules_path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    return {
        str(rule["code"]): dict(rule)
        for rule in payload.get("rules", [])
        if "code" in rule
    }


def compute_addon_count(customer_data: dict[str, Any]) -> int:
    """Count subscribed optional add-on services for a customer."""
    return sum(1 for col in ADDON_FIELDS if customer_data.get(col) == "Yes")


def evaluate_condition(context: dict[str, Any], condition: dict[str, Any]) -> bool:
    """Evaluate a single declarative rule condition without using eval."""
    field = str(condition.get("field", ""))
    op = str(condition.get("op", ""))
    expected = condition.get("value")
    actual = context.get(field)

    if actual is None:
        return False
    if op == "eq":
        return actual == expected
    if op == "in":
        return isinstance(expected, (list, tuple, set)) and actual in expected
    if op == "lte":
        return float(actual) <= float(expected)
    if op == "gte":
        return float(actual) >= float(expected)
    if op == "lt":
        return float(actual) < float(expected)
    if op == "gt":
        return float(actual) > float(expected)
    raise ValueError(f"Unsupported retention rule operator: '{op}'")


def extract_top_positive_shap_drivers(
    contributions: list[dict[str, Any]] | None,
    top_n: int = 5,
) -> dict[str, dict[str, Any]]:
    """Extract top N positive SHAP contributors mapped to canonical rule drivers."""
    if not contributions:
        return {}
    positive = [c for c in contributions if float(c.get("shap_value", 0.0)) > 0.0]
    positive.sort(key=lambda c: float(c["shap_value"]), reverse=True)

    driver_hits: dict[str, dict[str, Any]] = {}
    for item in positive[:top_n]:
        raw_feature = str(item.get("feature", ""))
        driver = SHAP_FEATURE_TO_DRIVER.get(raw_feature, raw_feature.lower())
        shap_val = float(item["shap_value"])
        if driver not in driver_hits or shap_val > driver_hits[driver]["shap_value"]:
            driver_hits[driver] = {
                "feature": raw_feature,
                "label": str(item.get("label", raw_feature)),
                "shap_value": round(shap_val, 4),
            }
    return driver_hits


def _format_rule_evidence(
    rule: dict[str, Any],
    context: dict[str, Any],
    probability: float,
    risk_band: str,
    segment_name: str | None,
    shap_hit: dict[str, Any] | None,
    monthly_p75: float,
) -> str:
    """Build transparent human-readable reason explaining why a retention rule fired."""
    parts: list[str] = []
    for cond in rule.get("conditions", []):
        field = str(cond.get("field", ""))
        if field == "monthly_charges_p75":
            parts.append(
                f"monthly charges (${float(context['monthly_charges']):,.2f}) >= 75th pct (${monthly_p75:,.2f})"
            )
        else:
            parts.append(f"{field}={context.get(field)}")

    risk_label = RISK_CATEGORY_LABELS.get(risk_band, risk_band.title())
    evidence = (
        f"Triggered by {', '.join(parts)}; model risk {risk_label} ({probability * 100:.1f}%)"
    )
    if risk_band == "high":
        evidence += " [Priority human follow-up]"
    if segment_name:
        evidence += f"; segment: {segment_name}"
    if shap_hit:
        evidence += (
            f"; SHAP top driver {shap_hit['label']} (+{shap_hit['shap_value']:.3f})"
        )
    return evidence


def evaluate_customer_recommendations(
    *,
    customer_data: dict[str, Any],
    probability: float,
    rules: list[dict[str, Any]],
    monthly_p75: float,
    medium_cutoff: float = 0.30,
    high_cutoff: float = 0.60,
    segment_name: str | None = None,
    shap_contributions: list[dict[str, Any]] | None = None,
    max_actions: int = 3,
) -> dict[str, Any]:
    """Evaluate retention rules for one scored customer and return prioritized actions.

    Low-risk customers receive no retention actions by default.
    """
    risk_band = assign_risk_band(
        probability, medium_cutoff=medium_cutoff, high_cutoff=high_cutoff
    )
    monthly_charges = float(customer_data.get("monthly_charges", 0.0))
    priority_score = round(float(probability) * monthly_charges, 2)
    addon_count = compute_addon_count(customer_data)

    context = {
        **customer_data,
        "monthly_charges": monthly_charges,
        "addon_count": addon_count,
        "monthly_charges_p75": monthly_charges >= float(monthly_p75),
    }

    shap_drivers = extract_top_positive_shap_drivers(shap_contributions, top_n=5)

    if risk_band == "low":
        return {
            "risk_band": risk_band,
            "risk_label": RISK_CATEGORY_LABELS[risk_band],
            "priority_score": priority_score,
            "addon_count": addon_count,
            "human_followup_recommended": False,
            "recommendations": [],
            "top_positive_drivers": list(shap_drivers.values()),
            "disclaimer": ADVISORY_DISCLAIMER,
        }

    matched: list[dict[str, Any]] = []
    for rule in rules:
        if not rule.get("enabled", True):
            continue
        allowed_bands = rule.get("risk_bands") or ["medium", "high"]
        if risk_band not in allowed_bands:
            continue
        conditions = rule.get("conditions", [])
        if not conditions or not all(evaluate_condition(context, c) for c in conditions):
            continue

        driver = rule.get("driver")
        shap_hit = shap_drivers.get(str(driver)) if driver else None
        is_human_channel = str(rule.get("channel", "")).lower() == "call"
        reason = _format_rule_evidence(
            rule=rule,
            context=context,
            probability=probability,
            risk_band=risk_band,
            segment_name=segment_name,
            shap_hit=shap_hit,
            monthly_p75=monthly_p75,
        )

        matched.append(
            {
                "rule_id": rule.get("id"),
                "rule_code": str(rule["code"]),
                "rule_name": str(rule.get("name", rule["code"])),
                "action": str(rule["action"]),
                "channel": str(rule["channel"]),
                "rule_priority": int(rule["priority"]),
                "shap_supported": shap_hit is not None,
                "shap_contribution": shap_hit["shap_value"] if shap_hit else 0.0,
                "human_escalated": risk_band == "high" and is_human_channel,
                "priority_score": priority_score,
                "reason": reason,
            }
        )

    # Order: High-risk human call escalation (if high), SHAP-driver alignment, lower rule_priority number, higher SHAP
    matched.sort(
        key=lambda item: (
            0 if item["human_escalated"] else 1,
            0 if item["shap_supported"] else 1,
            item["rule_priority"],
            -float(item["shap_contribution"]),
        )
    )

    return {
        "risk_band": risk_band,
        "risk_label": RISK_CATEGORY_LABELS[risk_band],
        "priority_score": priority_score,
        "addon_count": addon_count,
        "human_followup_recommended": risk_band == "high",
        "recommendations": matched[:max_actions],
        "top_positive_drivers": list(shap_drivers.values()),
        "disclaimer": ADVISORY_DISCLAIMER,
    }
