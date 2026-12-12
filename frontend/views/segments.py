import pandas as pd
import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.charts.builders import (
    build_cluster_metric_bar,
    build_cluster_stacked_dist_bar,
    build_elbow_chart,
    build_pca_cluster_scatter,
    build_silhouette_chart,
)
from frontend.components.api_status import fetch_health_or_render_error
from frontend.components.chart_card import render_chart_card
from frontend.components.empty_state import render_api_error, render_empty_state
from frontend.components.export import records_to_csv_bytes
from frontend.components.header import render_page_header
from frontend.components.kpi_card import kpi_card


def _render_run_controls(client) -> None:
    """Render clustering execution controls for Auto (k=2..8) or fixed k."""
    with st.container(border=True):
        st.markdown("**Run K-Means Segmentation**")
        st.caption(
            "Clusters customers using behavioral & spend features only "
            "(customerID, Churn, demographics, and predicted probabilities are excluded)."
        )
        c1, c2 = st.columns([2, 1])
        with c1:
            mode = st.selectbox(
                "Cluster count selection",
                options=["Auto (optimal k from 2–8)"] + [f"k = {val}" for val in range(2, 9)],
                key="segment_k_choice",
            )
        with c2:
            st.write("")
            run_clicked = st.button(
                "Run K-Means Clustering",
                type="primary",
                width="stretch",
                key="run_kmeans_btn",
            )

        if run_clicked:
            chosen_k = None if mode.startswith("Auto") else int(mode.split("=")[1].strip())
            try:
                with st.spinner("Evaluating k=2..8, fitting K-Means, and profiling clusters..."):
                    client.run_segmentation(k=chosen_k)
                st.toast("Customer segmentation updated successfully.")
                st.rerun()
            except APIError as exc:
                render_api_error(exc.message, exc.detail, retry_key="retry_run_seg")


def _format_profile_table(clusters: list[dict]) -> pd.DataFrame:
    """Format cluster profile summaries into an operator-friendly table."""
    rows = []
    for cluster in sorted(clusters, key=lambda c: int(c["cluster_no"])):
        top_contract = next(iter(cluster.get("contract_distribution", {})), "—")
        top_internet = next(iter(cluster.get("internet_service_distribution", {})), "—")
        top_payment = next(iter(cluster.get("payment_method_distribution", {})), "—")
        rows.append(
            {
                "Cluster": cluster["name"],
                "Customers": int(cluster["customer_count"]),
                "Share (%)": round(float(cluster["customer_share_pct"]), 2),
                "Avg Tenure (mo)": round(float(cluster["avg_tenure"]), 1),
                "Avg Monthly ($)": round(float(cluster["avg_monthly_charges"]), 2),
                "Avg Total ($)": round(float(cluster["avg_total_charges"]), 2),
                "Avg Add-ons": round(float(cluster["avg_addon_count"]), 2),
                "Top Contract": top_contract,
                "Top Internet": top_internet,
                "Top Payment": top_payment,
                "Observed Churn (%)": round(float(cluster["observed_churn_pct"]), 2),
            }
        )
    return pd.DataFrame(rows)


def render() -> None:
    """Render the Customer Segmentation page."""
    health = fetch_health_or_render_error("segments")
    model_version = health.get("model_version") if health else None
    dataset_loaded = bool(health.get("dataset_loaded")) if health else False

    if not dataset_loaded:
        render_page_header(
            title="Customer Segmentation",
            description="Behavioral K-Means clustering, optimal k diagnostics, and customer profiles.",
            data_as_of=None,
            model_version=model_version,
            action_label="Settings",
            action_page="views/settings.py",
        )
        render_empty_state(
            title="Dataset required for segmentation",
            reason="Ingest the Telco Customer Churn dataset first before running K-Means clustering.",
            action_label="Go to Settings",
            action_page="views/settings.py",
        )
        return

    client = get_api_client()

    with st.sidebar:
        st.divider()
        st.subheader("Segmentation Filters")
        cluster_filter_label = st.selectbox(
            "Cluster filter",
            options=["All Clusters"] + [f"Cluster {i}" for i in range(1, 9)],
            key="seg_filter_cluster",
        )
        contract_filter = st.selectbox(
            "Contract type",
            options=["All", "Month-to-month", "One year", "Two year"],
            key="seg_filter_contract",
        )
        internet_filter = st.selectbox(
            "Internet service",
            options=["All", "Fiber optic", "DSL", "No"],
            key="seg_filter_internet",
        )

    cluster_no_param = None
    if cluster_filter_label != "All Clusters":
        cluster_no_param = int(cluster_filter_label.replace("Cluster", "").strip()) - 1

    try:
        data = client.get_segmentation(
            cluster_no=cluster_no_param,
            contract=contract_filter,
            internet_service=internet_filter,
        )
    except APIError as exc:
        render_page_header(
            title="Customer Segmentation",
            description="Behavioral K-Means clustering, optimal k diagnostics, and customer profiles.",
            data_as_of="Loaded",
            model_version=model_version,
            action_label="Overview",
            action_page="views/overview.py",
        )
        if exc.status_code == 404:
            _render_run_controls(client)
            render_empty_state(
                title="No active segmentation run",
                reason="Click 'Run K-Means Clustering' above to evaluate k=2..8 and persist customer clusters.",
            )
            return
        render_api_error(exc.message, exc.detail, retry_key="retry_segments_fetch")
        return

    if not data.get("run_id") or not data.get("clusters"):
        render_page_header(
            title="Customer Segmentation",
            description="Behavioral K-Means clustering, optimal k diagnostics, and customer profiles.",
            data_as_of="Loaded",
            model_version=model_version,
            action_label="Overview",
            action_page="views/overview.py",
        )
        _render_run_controls(client)
        render_empty_state(
            title="No active segmentation run",
            reason="Click 'Run K-Means Clustering' above to evaluate k=2..8 and persist customer clusters.",
        )
        return

    created_at = str(data.get("created_at", ""))[:10] or "Loaded"
    render_page_header(
        title="Customer Segmentation",
        description="Behavioral K-Means clustering, optimal k diagnostics, and customer profiles.",
        data_as_of=created_at,
        model_version=model_version,
        action_label="Overview",
        action_page="views/overview.py",
    )

    k_val = int(data["k"])
    silhouette = float(data["silhouette"])
    total_customers = int(data["total_customers"])
    filtered_customers = int(data["filtered_customers"])
    clusters = data.get("clusters", [])
    k_evaluation = data.get("k_evaluation", [])
    pca_points = data.get("pca_points", [])
    pca_variance = data.get("pca_variance_ratio", [0.0, 0.0])

    highest_churn_cluster = max(
        clusters, key=lambda c: float(c.get("observed_churn_pct", 0.0)), default=None
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(
            "Selected clusters (k)",
            value=f"{k_val}",
            note="Data-driven selection across k=2..8",
        )
    with c2:
        kpi_card(
            "Silhouette score",
            value=f"{silhouette:.4f}",
            note=f"Inertia: {float(data['inertia']):,.0f}",
        )
    with c3:
        kpi_card(
            "Segmented customers",
            value=f"{filtered_customers:,}",
            note=f"of {total_customers:,} total active records",
        )
    with c4:
        if highest_churn_cluster:
            kpi_card(
                "Highest observed churn",
                value=f"{float(highest_churn_cluster['observed_churn_pct']):.2f}%",
                note=f"{highest_churn_cluster['name']} (descriptive)",
            )
        else:
            kpi_card("Highest observed churn", value=None, missing="cluster data")

    with st.expander("Clustering configuration & re-run controls", expanded=False):
        st.info(data.get("selection_reason", ""))
        st.caption(f"Clustering input features: {', '.join(data.get('features', []))}")
        _render_run_controls(client)

    tab_overview, tab_diagnostics, tab_distributions, tab_lookup = st.tabs(
        [
            "PCA & Cluster Profiles",
            "Optimal k Diagnostics",
            "Cluster Distributions",
            "Customer Lookup & Value × Risk",
        ]
    )

    with tab_overview:
        left, right = st.columns([3, 2])
        with left:
            render_chart_card(
                key="seg_pca_scatter",
                title="2D PCA cluster projection",
                subtitle="Filtered sample projected onto first two principal components; hover for customer attributes.",
                fig=build_pca_cluster_scatter(pca_points, clusters, pca_variance),
                source="K-Means + PCA (k-means inputs exclude customerID & Churn)",
                row_count=len(pca_points),
            )
        with right:
            render_chart_card(
                key="seg_customer_counts",
                title="Customers per cluster",
                subtitle="Customer volume distribution across discovered clusters.",
                fig=build_cluster_metric_bar(
                    clusters,
                    metric_key="customer_count",
                    yaxis_title="Customers",
                    value_format="int",
                    height=440,
                ),
                source="PostgreSQL/SQLite customer_segments",
                row_count=total_customers,
            )

        st.subheader("Cluster profiles")
        profile_df = _format_profile_table(clusters)
        st.dataframe(profile_df, width="stretch", hide_index=True)

        for cluster in sorted(clusters, key=lambda c: int(c["cluster_no"])):
            st.caption(f"**{cluster['name']}**: {cluster.get('description', '')}")

        with st.expander("Rename clusters & export profiles"):
            r1, r2, r3 = st.columns([2, 2, 1])
            cluster_options = {c["name"]: c["id"] for c in clusters}
            with r1:
                selected_cluster_name = st.selectbox(
                    "Cluster to rename",
                    options=list(cluster_options.keys()),
                    key="rename_cluster_select",
                )
            with r2:
                new_name = st.text_input(
                    "New cluster name (max 60 chars)",
                    value=selected_cluster_name,
                    max_chars=60,
                    key="rename_cluster_input",
                )
            with r3:
                st.write("")
                if st.button("Save Name", width="stretch", key="save_cluster_name_btn"):
                    try:
                        client.rename_cluster(cluster_options[selected_cluster_name], new_name.strip())
                        st.toast("Cluster name updated.")
                        st.rerun()
                    except APIError as exc:
                        render_api_error(exc.message, exc.detail, retry_key="retry_rename_cluster")

            st.download_button(
                label="Download Cluster Profiles (CSV)",
                data=records_to_csv_bytes(clusters),
                file_name=f"customer_clusters_k{k_val}.csv",
                mime="text/csv",
                key="download_cluster_profiles_csv",
            )

    with tab_diagnostics:
        st.info(data.get("selection_reason", ""))
        d1, d2 = st.columns(2)
        with d1:
            render_chart_card(
                key="seg_elbow_curve",
                title="Elbow method (within-cluster inertia)",
                subtitle="Evaluated across k=2..8 on standardized behavioral features.",
                fig=build_elbow_chart(k_evaluation, selected_k=k_val),
                source="scikit-learn KMeans",
                row_count=len(k_evaluation),
            )
        with d2:
            render_chart_card(
                key="seg_silhouette_scores",
                title="Silhouette score comparison",
                subtitle="Higher silhouette indicates denser, better-separated behavioral clusters.",
                fig=build_silhouette_chart(k_evaluation, selected_k=k_val),
                source="scikit-learn silhouette_score",
                row_count=len(k_evaluation),
            )

        eval_df = pd.DataFrame(
            [
                {
                    "k": int(row["k"]),
                    "Inertia (SSE)": round(float(row["inertia"]), 2),
                    "Silhouette Score": round(float(row["silhouette"]), 4),
                    "Multi-Seed Stability (ARI)": round(float(row["stability_ari"]), 4),
                    "Selected": "Yes" if int(row["k"]) == k_val else "",
                }
                for row in k_evaluation
            ]
        )
        st.dataframe(eval_df, width="stretch", hide_index=True)

    with tab_distributions:
        m1, m2, m3 = st.columns(3)
        with m1:
            render_chart_card(
                key="seg_avg_tenure",
                title="Average tenure by cluster",
                subtitle="Mean customer tenure in months.",
                fig=build_cluster_metric_bar(
                    clusters,
                    metric_key="avg_tenure",
                    yaxis_title="Avg tenure (months)",
                    value_format="number",
                    height=380,
                ),
                row_count=len(clusters),
            )
        with m2:
            render_chart_card(
                key="seg_avg_monthly",
                title="Average monthly charges",
                subtitle="Mean monthly recurring spend per cluster.",
                fig=build_cluster_metric_bar(
                    clusters,
                    metric_key="avg_monthly_charges",
                    yaxis_title="Monthly charges ($)",
                    value_format="currency",
                    height=380,
                ),
                row_count=len(clusters),
            )
        with m3:
            render_chart_card(
                key="seg_observed_churn",
                title="Observed churn rate (descriptive)",
                subtitle="Historical churn rate inside each cluster (excluded from training).",
                fig=build_cluster_metric_bar(
                    clusters,
                    metric_key="observed_churn_pct",
                    yaxis_title="Observed churn (%)",
                    value_format="pct",
                    height=380,
                ),
                row_count=len(clusters),
            )

        s1, s2 = st.columns(2)
        with s1:
            render_chart_card(
                key="seg_contract_dist",
                title="Contract distribution by cluster",
                subtitle="Share of Month-to-month, One year, and Two year contracts.",
                fig=build_cluster_stacked_dist_bar(
                    clusters,
                    dist_key="contract_distribution",
                    height=360,
                ),
                row_count=len(clusters),
            )
        with s2:
            render_chart_card(
                key="seg_internet_dist",
                title="Internet service distribution by cluster",
                subtitle="Share of Fiber optic, DSL, and No internet service.",
                fig=build_cluster_stacked_dist_bar(
                    clusters,
                    dist_key="internet_service_distribution",
                    height=360,
                ),
                row_count=len(clusters),
            )

        render_chart_card(
            key="seg_payment_dist",
            title="Payment method distribution by cluster",
            subtitle="Billing channel mix across behavioral segments.",
            fig=build_cluster_stacked_dist_bar(
                clusters,
                dist_key="payment_method_distribution",
                height=340,
            ),
            row_count=len(clusters),
        )

    with tab_lookup:
        st.subheader("Individual customer cluster lookup")
        with st.form("customer_cluster_lookup_form"):
            l1, l2 = st.columns([3, 1])
            with l1:
                customer_id_input = st.text_input(
                    "Customer ID",
                    placeholder="e.g. 7590-VHVEG",
                    key="segment_lookup_customer_id",
                )
            with l2:
                st.write("")
                lookup_submitted = st.form_submit_button("Lookup Cluster", width="stretch")

        if lookup_submitted:
            clean_id = customer_id_input.strip()
            if not clean_id:
                st.warning("Enter a valid Customer ID (for example: 7590-VHVEG).")
            else:
                try:
                    cust = client.get_customer_segment(clean_id)
                    m_a, m_b, m_c, m_d = st.columns(4)
                    with m_a:
                        kpi_card("Assigned cluster", value=cust["cluster_name"])
                    with m_b:
                        kpi_card(
                            "Tenure & Contract",
                            value=f"{cust['tenure']} mo",
                            note=cust["contract"],
                        )
                    with m_c:
                        kpi_card(
                            "Monthly / Total",
                            value=f"${float(cust['monthly_charges']):,.2f}",
                            note=f"Total: ${float(cust['total_charges']):,.2f}",
                        )
                    with m_d:
                        prob = cust.get("probability")
                        churn_flag = cust.get("churn")
                        churn_label = (
                            "Yes"
                            if churn_flag is True
                            else ("No" if churn_flag is False else "Unknown")
                        )
                        risk_val = f"{float(prob) * 100:.1f}%" if prob is not None else "Not scored"
                        risk_note = (
                            f"Risk: {cust['risk_band']} · Churn: {churn_label}"
                            if cust.get("risk_band")
                            else f"Observed churn: {churn_label}"
                        )
                        kpi_card("Churn status / risk", value=risk_val, note=risk_note)

                    st.caption(
                        f"Internet: {cust['internet_service']} | Payment: {cust['payment_method']} — "
                        f"{cust['cluster_profile'].get('description', '')}"
                    )
                except APIError as exc:
                    render_api_error(exc.message, exc.detail, retry_key="retry_customer_seg_lookup")

        st.divider()
        st.subheader("Value × Risk Grid")
        st.caption(
            "Cross-tabulates median monthly-charge tiers against churn model risk bands "
            "(separate from unsupervised K-Means features)."
        )
        vxr = data.get("value_x_risk", [])
        if vxr:
            vxr_df = pd.DataFrame(
                [
                    {
                        "Value Tier": item["value_tier"],
                        "Risk Band": item["risk_band"],
                        "Customers": int(item["customers"]),
                        "Monthly Revenue ($)": round(float(item["total_monthly_charges"]), 2),
                    }
                    for item in vxr
                ]
            )
            st.dataframe(vxr_df, width="stretch", hide_index=True)
        else:
            st.info("Score customers with the active ML model to populate the Value × Risk grid.")


render()
