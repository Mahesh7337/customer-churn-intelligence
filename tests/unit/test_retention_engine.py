from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.core.config import Settings
from ml.recommend import (
    ADVISORY_DISCLAIMER,
    evaluate_condition,
    evaluate_customer_recommendations,
    load_rules_metadata,
    validate_status_transition,
)

CONFIG_DIR = Path("config")


def _rules_as_list() -> list[dict]:
    meta = load_rules_metadata(CONFIG_DIR)
    return [
        {**rule, "id": f"rule-{code}"}
        for code, rule in sorted(meta.items(), key=lambda kv: kv[1]["priority"])
    ]


def test_settings_validates_risk_thresholds() -> None:
    """Settings rejects medium threshold >= high threshold."""
    valid = Settings(
        _env_file=None,
        DATABASE_URL="sqlite:///:memory:",
        API_KEY="k1",
        ADMIN_API_KEY="k2",
        RISK_MEDIUM_CUTOFF=0.25,
        RISK_HIGH_CUTOFF=0.55,
    )
    assert valid.risk_medium_cutoff == 0.25
    assert valid.risk_high_cutoff == 0.55

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            DATABASE_URL="sqlite:///:memory:",
            API_KEY="k1",
            ADMIN_API_KEY="k2",
            RISK_MEDIUM_CUTOFF=0.65,
            RISK_HIGH_CUTOFF=0.60,
        )


def test_rule_condition_evaluator_supports_safe_operators() -> None:
    """Condition evaluator validates eq, in, lte, gte and rejects unsupported operators."""
    ctx = {"contract": "Month-to-month", "tenure": 6, "internet_service": "Fiber optic"}
    assert evaluate_condition(ctx, {"field": "contract", "op": "eq", "value": "Month-to-month"})
    assert evaluate_condition(ctx, {"field": "internet_service", "op": "in", "value": ["DSL", "Fiber optic"]})
    assert evaluate_condition(ctx, {"field": "tenure", "op": "lte", "value": 12})
    assert not evaluate_condition(ctx, {"field": "tenure", "op": "gte", "value": 12})

    with pytest.raises(ValueError, match="Unsupported"):
        evaluate_condition(ctx, {"field": "tenure", "op": "eval", "value": "1"})


def test_low_risk_customer_receives_no_actions_by_default() -> None:
    """Low Risk customers get no retention offers by default."""
    rules = _rules_as_list()
    customer = {
        "customer_id": "TEST-LOW",
        "tenure": 6,
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "No",
        "streaming_movies": "No",
        "contract": "Month-to-month",
        "payment_method": "Electronic check",
        "monthly_charges": 95.0,
    }
    res = evaluate_customer_recommendations(
        customer_data=customer,
        probability=0.18,
        rules=rules,
        monthly_p75=89.85,
        medium_cutoff=0.30,
        high_cutoff=0.60,
    )
    assert res["risk_band"] == "low"
    assert res["risk_label"] == "Low Risk"
    assert res["recommendations"] == []
    assert res["human_followup_recommended"] is False
    assert res["disclaimer"] == ADVISORY_DISCLAIMER


def test_high_risk_customer_uses_attributes_segment_and_shap_drivers() -> None:
    """High Risk customer matches domain rules, prioritizes Call outreach, and cites SHAP + segment."""
    rules = _rules_as_list()
    customer = {
        "customer_id": "TEST-HIGH",
        "tenure": 4,
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "No",
        "contract": "Month-to-month",
        "payment_method": "Electronic check",
        "monthly_charges": 98.5,
    }
    shap_contribs = [
        {"feature": "PaymentMethod", "label": "Payment method", "shap_value": 0.62},
        {"feature": "Contract", "label": "Contract type", "shap_value": 0.49},
        {"feature": "MonthlyCharges", "label": "Monthly charges", "shap_value": 0.35},
    ]
    res = evaluate_customer_recommendations(
        customer_data=customer,
        probability=0.78,
        rules=rules,
        monthly_p75=89.85,
        medium_cutoff=0.30,
        high_cutoff=0.60,
        segment_name="Cluster 2",
        shap_contributions=shap_contribs,
        max_actions=3,
    )

    assert res["risk_band"] == "high"
    assert res["risk_label"] == "High Risk"
    assert res["human_followup_recommended"] is True
    assert res["priority_score"] == round(0.78 * 98.5, 2)
    assert len(res["recommendations"]) == 3
    # Call outreach rules backed by SHAP are prioritized first on High Risk
    top = res["recommendations"][0]
    assert top["rule_code"] == "R01"
    assert top["channel"] == "Call"
    assert top["shap_supported"] is True
    assert "Priority human follow-up" in top["reason"]
    assert "segment: Cluster 2" in top["reason"]
    assert "SHAP top driver Contract type (+0.490)" in top["reason"]


def test_no_internet_customer_does_not_trigger_service_addon_rules() -> None:
    """Service-related rules only fire when customer data shows relevant service usage."""
    rules = _rules_as_list()
    customer = {
        "customer_id": "TEST-NO-NET",
        "tenure": 30,
        "internet_service": "No",
        "online_security": "No internet service",
        "online_backup": "No internet service",
        "device_protection": "No internet service",
        "tech_support": "No internet service",
        "streaming_tv": "No internet service",
        "streaming_movies": "No internet service",
        "contract": "One year",
        "payment_method": "Electronic check",
        "monthly_charges": 20.5,
    }
    res = evaluate_customer_recommendations(
        customer_data=customer,
        probability=0.42,
        rules=rules,
        monthly_p75=89.85,
    )
    assert res["risk_band"] == "medium"
    fired_codes = [item["rule_code"] for item in res["recommendations"]]
    assert fired_codes == ["R05"]


def test_status_transition_validation() -> None:
    """Valid transitions succeed and disallowed jumps raise ValueError."""
    validate_status_transition("new", "accepted")
    validate_status_transition("accepted", "contacted")
    validate_status_transition("contacted", "retained")

    with pytest.raises(ValueError, match="not allowed"):
        validate_status_transition("new", "retained")

    with pytest.raises(ValueError, match="Invalid"):
        validate_status_transition("new", "bogus_status")
