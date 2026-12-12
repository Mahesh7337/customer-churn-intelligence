import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import (
    build_retention_rule_bar_chart,
    build_retention_status_donut,
)
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.export import records_to_csv_bytes
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card

ALLOWED_STATUSES = ["new", "accepted", "contacted", "dismissed", "retained", "churned"]


def _render_customer_action_card(client, action: dict) -> None:
    """Render one prioritized recommendation card with transparent evidence and status editor."""
    badge = "Priority Human Follow-up · " if action.get("human_followup_recommended") else ""
    with st.container(border=True):
        h1, h2 = st.columns([3, 1])
        with h1:
            st.markdown(
                f"**{action['rule_code']} · {action['action']}** "
                f"(`{action['channel']}` · {badge}Status: `{action['status']}`)"
            )
            st.caption(action["reason"])
            if action.get("owner") or action.get("notes"):
                st.caption(
                    f"Owner: {action.get('owner') or '—'} | Notes: {action.get('notes') or '—'}"
                )
        with h2:
            with st.form(f"update_rec_{action['id']}"):
                new_status = st.selectbox(
                    "Status",
                    options=ALLOWED_STATUSES,
                    index=ALLOWED_STATUSES.index(action["status"])
                    if action["status"] in ALLOWED_STATUSES
                    else 0,
                    key=f"status_{action['id']}",
                )
                owner = st.text_input(
                    "Owner",
                    value=action.get("owner") or "",
                    placeholder="Assignee",
                    key=f"owner_{action['id']}",
                )
                notes = st.text_input(
                    "Notes",
                    value=action.get("notes") or "",
                    placeholder="Outreach notes",
                    key=f"notes_{action['id']}",
                )
                if st.form_submit_button("Update", width="stretch"):
                    try:
                        client.update_recommendation(
                            str(action["id"]),
                            status=new_status,
                            owner=owner,
                            notes=notes,
                        )
                        st.toast(f"Updated {action['rule_code']} to {new_status}.")
                        st.rerun()
                    except APIError as exc:
                        render_api_error(
                            exc.message, exc.detail, retry_key=f"retry_rec_{action['id']}"
                        )


def render() -> None:
    """Render the Retention Recommendations page."""
    health = fetch_health_or_render_error("retention")
    model_version = health.get("model_version") if health else None
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    if not dataset_loaded or not model_version:
        render_page_header(
            title="Retention Recommendations",
            description="Rule-based retention actions prioritised by expected revenue at risk.",
            data_as_of="Loaded" if dataset_loaded else None,
            model_version=model_version,
            action_label="Settings",
            action_page="views/settings.py",
        )
        missing_reason = (
            "Ingest customer data first before generating churn predictions and retention suggestions."
            if not dataset_loaded
            else "Train and activate a churn prediction model before generating retention suggestions."
        )
        render_empty_state(
            title="Retention prerequisites not met",
            reason=missing_reason,
            action_label="Go to Settings",
            action_page="views/settings.py",
        )
        return

    client = get_api_client()

    with st.sidebar:
        st.divider()
        st.subheader("Retention Queue Filters")
        risk_filter = st.selectbox(
            "Risk tier",
            options=["All", "high", "medium"],
            key="ret_filter_risk",
        )
        status_filter = st.selectbox(
            "Workflow status",
            options=["All"] + ALLOWED_STATUSES,
            key="ret_filter_status",
        )
        channel_filter = st.selectbox(
            "Outreach channel",
            options=["All", "Call", "Email", "SMS"],
            key="ret_filter_channel",
        )
        rule_filter = st.selectbox(
            "Rule code",
            options=["All", "R01", "R02", "R03", "R04", "R05", "R06", "R07"],
            key="ret_filter_rule",
        )
        search_id = st.text_input(
            "Search customer ID",
            placeholder="e.g. 7145-FEJWU",
            key="ret_filter_search",
        )

    page = int(st.session_state.get("ret_queue_page", 1))
    try:
        queue = client.get_recommendations(
            risk_band=risk_filter,
            status=status_filter,
            channel=channel_filter,
            rule_code=rule_filter,
            search=search_id,
            page=page,
            page_size=20,
        )
    except APIError as exc:
        render_page_header(
            title="Retention Recommendations",
            description="Rule-based retention actions prioritised by expected revenue at risk.",
            data_as_of="Loaded",
            model_version=model_version,
            action_label="Overview",
            action_page="views/overview.py",
        )
        render_api_error(exc.message, exc.detail, retry_key="retry_retention_queue")
        return

    render_page_header(
        title="Retention Recommendations",
        description="Rule-based retention actions prioritised by expected revenue at risk.",
        data_as_of="Loaded",
        model_version=model_version,
        action_label="Overview",
        action_page="views/overview.py",
    )

    st.info(queue["disclaimer"])

    thresholds = queue["thresholds"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card(
            "Queued customers",
            value=f"{queue['queued_customers']:,}",
            note=f"{queue['total_actions']:,} triggered actions",
        )
    with k2:
        kpi_card(
            "High Risk priority outreach",
            value=f"{queue['high_risk_customers']:,}",
            note=f"Prob >= {thresholds['high_cutoff']:.0%} · human follow-up",
        )
    with k3:
        kpi_card(
            "Medium Risk watchlist",
            value=f"{queue['medium_risk_customers']:,}",
            note=f"Prob {thresholds['medium_cutoff']:.0%}–<{thresholds['high_cutoff']:.0%}",
        )
    with k4:
        kpi_card(
            "Monthly revenue in scope",
            value=f"${float(queue['monthly_revenue_in_scope']):,.2f}",
            note="Ranked by probability × monthly spend",
        )

    ctrl1, ctrl2 = st.columns([3, 1])
    with ctrl1:
        st.caption(
            "Low Risk customers receive no offers by default. Queue ordering uses expected revenue at risk "
            "(probability × monthly charges) plus SHAP top-driver alignment when available."
        )
    with ctrl2:
        if st.button(
            "Generate / Refresh Queue",
            type="primary",
            width="stretch",
            key="generate_retention_btn",
        ):
            try:
                with st.spinner("Evaluating retention rules across scored customers..."):
                    res = client.generate_recommendations()
                st.toast(
                    f"Generated {res['recommendations_created']:,} actions across "
                    f"{res['eligible_risk_predictions']:,} Medium/High risk customers."
                )
                st.session_state["ret_queue_page"] = 1
                st.rerun()
            except APIError as exc:
                render_api_error(exc.message, exc.detail, retry_key="retry_gen_retention")

    tab_queue, tab_customer, tab_rules = st.tabs(
        ["Priority Work Queue", "Customer Lookup", "Rules & Risk Thresholds"]
    )

    with tab_queue:
        if queue["queued_customers"] == 0:
            render_empty_state(
                title="No matching retention recommendations",
                reason="Click 'Generate / Refresh Queue' above to score active Medium/High risk customers, or relax sidebar filters.",
            )
        else:
            c_left, c_right = st.columns(2)
            with c_left:
                render_chart_card(
                    key="ret_actions_by_rule",
                    title="Queued actions by retention rule",
                    subtitle="Number of active recommendations triggered per business rule.",
                    fig=build_retention_rule_bar_chart(queue["rule_counts"]),
                    row_count=queue["total_actions"],
                )
            with c_right:
                render_chart_card(
                    key="ret_status_split",
                    title="Recommendation workflow status",
                    subtitle="Progress across new, accepted, contacted, retained, and dismissed actions.",
                    fig=build_retention_status_donut(queue["status_counts"]),
                    row_count=queue["total_actions"],
                )

            summary_rows = [
                {
                    "Customer ID": g["customer_id"] or "Ad-hoc",
                    "Risk Tier": g["risk_label"],
                    "Churn Prob (%)": round(float(g["probability"]) * 100, 1),
                    "Monthly ($)": round(float(g["monthly_charges"]), 2),
                    "Priority Score ($)": round(float(g["priority_score"]), 2),
                    "Tenure (mo)": g["tenure"],
                    "Contract": g["contract"],
                    "Segment": g.get("segment_name") or "Unassigned",
                    "Top Action": g["actions"][0]["action"] if g["actions"] else "—",
                }
                for g in queue["customer_groups"]
            ]
            st.subheader(
                f"Prioritized customer queue (Page {queue['page']} of {queue['total_pages']})"
            )
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

            p1, p2, p3 = st.columns([1, 2, 1])
            with p1:
                if st.button("Previous Page", disabled=queue["page"] <= 1, key="ret_prev_page"):
                    st.session_state["ret_queue_page"] = queue["page"] - 1
                    st.rerun()
            with p3:
                if st.button(
                    "Next Page",
                    disabled=queue["page"] >= queue["total_pages"],
                    key="ret_next_page",
                ):
                    st.session_state["ret_queue_page"] = queue["page"] + 1
                    st.rerun()

            st.download_button(
                label="Download Current Page Actions (CSV)",
                data=records_to_csv_bytes(queue["items"]),
                file_name="retention_work_queue.csv",
                mime="text/csv",
                key="download_retention_csv",
            )

            st.subheader("Customer action cards")
            for idx, group in enumerate(queue["customer_groups"]):
                label = (
                    f"{group['customer_id'] or 'Ad-hoc'} — {group['risk_label']} "
                    f"({float(group['probability']) * 100:.1f}%) · Priority ${float(group['priority_score']):,.2f} · "
                    f"{group.get('segment_name') or 'No segment'}"
                )
                with st.expander(label, expanded=(idx == 0)):
                    st.caption(
                        f"Tenure: {group['tenure']} mo | Contract: {group['contract']} | "
                        f"Internet: {group['internet_service']} | Payment: {group['payment_method']} | "
                        f"Add-ons: {group['addon_count']}"
                    )
                    for action in group["actions"]:
                        _render_customer_action_card(client, action)

    with tab_customer:
        st.subheader("Inspect individual customer recommendations")
        with st.form("customer_retention_lookup_form"):
            l1, l2 = st.columns([3, 1])
            with l1:
                cust_input = st.text_input(
                    "Customer ID",
                    placeholder="e.g. 7145-FEJWU",
                    key="ret_lookup_customer_id",
                )
            with l2:
                st.write("")
                lookup_btn = st.form_submit_button("Inspect Customer", width="stretch")

        if lookup_btn:
            clean_cid = cust_input.strip()
            if not clean_cid:
                st.warning("Enter a valid Customer ID.")
            else:
                try:
                    cust = client.get_customer_recommendations(clean_cid)
                    a1, a2, a3, a4 = st.columns(4)
                    with a1:
                        kpi_card(
                            "Risk category",
                            value=cust["risk_label"],
                            note=f"Churn prob: {float(cust['probability']) * 100:.1f}%",
                        )
                    with a2:
                        kpi_card(
                            "Priority score",
                            value=f"${float(cust['priority_score']):,.2f}",
                            note=f"Monthly: ${float(cust['monthly_charges']):,.2f}",
                        )
                    with a3:
                        kpi_card(
                            "Tenure & Contract",
                            value=f"{cust['tenure']} mo",
                            note=cust["contract"],
                        )
                    with a4:
                        kpi_card(
                            "Cluster segment",
                            value=cust.get("segment_name") or "Unassigned",
                            note=f"Add-ons: {cust['addon_count']}",
                        )

                    if cust.get("top_positive_drivers"):
                        drivers_text = ", ".join(
                            f"{d['label']} (+{float(d['shap_value']):.3f})"
                            for d in cust["top_positive_drivers"]
                        )
                        st.caption(f"Top positive SHAP risk drivers: {drivers_text}")

                    if cust["risk_band"] == "low" or not cust["actions"]:
                        st.success(
                            "Customer is classified as Low Risk (no retention action recommended by default)."
                        )
                    else:
                        for action in cust["actions"]:
                            _render_customer_action_card(client, action)
                except APIError as exc:
                    render_api_error(exc.message, exc.detail, retry_key="retry_cust_ret_lookup")

    with tab_rules:
        st.subheader("Configured retention rules & risk thresholds")
        try:
            rules_payload = client.get_retention_rules()
            rule_rows = [
                {
                    "Code": r["code"],
                    "Rule Name": r["name"],
                    "Channel": r["channel"],
                    "Priority": r["priority"],
                    "Driver": r.get("driver") or "—",
                    "Risk Bands": ", ".join(r.get("risk_bands", [])),
                    "Suggested Action": r["action"],
                    "Enabled": "Yes" if r["enabled"] else "No",
                }
                for r in rules_payload.get("rules", [])
            ]
            st.dataframe(pd.DataFrame(rule_rows), width="stretch", hide_index=True)
        except APIError as exc:
            render_api_error(exc.message, exc.detail, retry_key="retry_load_rules")

        with st.expander("Update risk classification thresholds (Admin)"):
            st.caption(
                "Risk bands are configurable cut-offs applied to actual churn model probabilities: "
                "Low < Medium cutoff <= Medium < High cutoff <= High."
            )
            with st.form("risk_thresholds_form"):
                t1, t2, t3 = st.columns(3)
                with t1:
                    med_val = st.number_input(
                        "Medium risk cutoff",
                        min_value=0.05,
                        max_value=0.90,
                        value=float(thresholds["medium_cutoff"]),
                        step=0.05,
                    )
                with t2:
                    high_val = st.number_input(
                        "High risk cutoff",
                        min_value=0.10,
                        max_value=0.95,
                        value=float(thresholds["high_cutoff"]),
                        step=0.05,
                    )
                with t3:
                    admin_key_input = st.text_input(
                        "Admin API Key",
                        type="password",
                        key="ret_admin_key",
                    )
                if st.form_submit_button("Save Risk Thresholds", width="stretch"):
                    if not admin_key_input.strip():
                        st.warning("Enter the Admin API Key to update risk thresholds.")
                    else:
                        try:
                            client.update_risk_thresholds(
                                medium_cutoff=float(med_val),
                                high_cutoff=float(high_val),
                                admin_key=admin_key_input.strip(),
                            )
                            st.toast("Risk thresholds updated and synchronized across predictions.")
                            st.rerun()
                        except APIError as exc:
                            render_api_error(
                                exc.message, exc.detail, retry_key="retry_save_thresholds"
                            )


render()
