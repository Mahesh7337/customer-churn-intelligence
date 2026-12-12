from typing import Any

import plotly.graph_objects as go

from frontend.charts.theme import apply_standard_layout


def _rate_axis_upper(rates: list[float]) -> float:
    """Compute Y/X-axis headroom so outside percentage labels never clip."""
    max_rate = max(rates) if rates else 0.0
    if max_rate <= 0:
        return 10.0
    padded = max_rate * 1.24
    return round(min(max(padded, max_rate + 5.0), 108.0), 1)


def build_churn_rate_bar_chart(rows: list[dict[str, Any]], category_label: str) -> go.Figure:
    """Build a responsive bar chart of churn rate (%) with outside data labels."""
    groups = [str(row["group"]) for row in rows]
    rates = [float(row["churn_rate"]) if row["churn_rate"] is not None else 0.0 for row in rows]
    totals = [int(row["total"]) for row in rows]
    churned = [int(row["churned"]) for row in rows]
    labels = [f"{r:.1f}%" for r in rates]
    upper = _rate_axis_upper(rates)

    use_horizontal = any(len(g) > 16 for g in groups) or len(groups) >= 6

    if use_horizontal:
        fig = go.Figure(
            data=[
                go.Bar(
                    x=rates,
                    y=groups,
                    orientation="h",
                    marker_color="#2563EB",
                    text=labels,
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=12, color="#0F172A"),
                    customdata=list(zip(churned, totals)),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Churn rate: %{x:.2f}%<br>"
                        "Churned: %{customdata[0]:,} / %{customdata[1]:,}<extra></extra>"
                    ),
                )
            ]
        )
        return apply_standard_layout(
            fig,
            height=380,
            margin=dict(l=24, r=56, t=24, b=56),
            xaxis_title="Churn rate (%)",
            yaxis_title=category_label,
            extra={
                "bargap": 0.30,
                "xaxis": {
                    "range": [0, upper],
                    "ticksuffix": "%",
                    "showgrid": True,
                    "gridcolor": "#E2E8F0",
                },
                "yaxis": {
                    "autorange": "reversed",
                    "showgrid": False,
                    "type": "category",
                },
            },
        )

    fig = go.Figure(
        data=[
            go.Bar(
                x=groups,
                y=rates,
                marker_color="#2563EB",
                text=labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=12, color="#0F172A"),
                customdata=list(zip(churned, totals)),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Churn rate: %{y:.2f}%<br>"
                    "Churned: %{customdata[0]:,} / %{customdata[1]:,}<extra></extra>"
                ),
            )
        ]
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=64, r=24, t=28, b=56),
        xaxis_title=category_label,
        yaxis_title="Churn rate (%)",
        extra={
            "bargap": 0.35,
            "xaxis": {"tickangle": 0, "type": "category"},
            "yaxis": {"range": [0, upper], "ticksuffix": "%"},
        },
    )


def build_churn_by_tenure_chart(rows: list[dict[str, Any]]) -> go.Figure:
    """Build a line chart of observed churn rate (%) across customer tenure bands."""
    bands = [str(row["group"]) for row in rows]
    rates = [float(row["churn_rate"]) if row["churn_rate"] is not None else 0.0 for row in rows]
    totals = [int(row["total"]) for row in rows]
    churned = [int(row["churned"]) for row in rows]
    labels = [f"{r:.1f}%" for r in rates]
    upper = _rate_axis_upper(rates)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=bands,
                y=rates,
                mode="lines+markers+text",
                text=labels,
                textposition="top center",
                textfont=dict(size=12, color="#0F172A"),
                cliponaxis=False,
                line=dict(color="#2563EB", width=3),
                marker=dict(size=9, color="#2563EB"),
                customdata=list(zip(churned, totals)),
                hovertemplate=(
                    "<b>Tenure %{x}</b><br>"
                    "Churn rate: %{y:.2f}%<br>"
                    "Churned: %{customdata[0]:,} / %{customdata[1]:,}<extra></extra>"
                ),
            )
        ]
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=64, r=32, t=32, b=56),
        xaxis_title="Tenure band",
        yaxis_title="Churn rate (%)",
        extra={
            "xaxis": {"tickangle": 0, "type": "category"},
            "yaxis": {"range": [0, upper], "ticksuffix": "%"},
        },
    )


def _build_donut_chart(
    labels: list[str],
    values: list[int],
    colors: list[str],
    hovertemplate: str,
) -> go.Figure:
    """Build a standardized donut chart with non-overlapping slice percentages and bottom legend."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                textposition="auto",
                insidetextorientation="horizontal",
                textfont=dict(size=12),
                sort=False,
                hovertemplate=hovertemplate,
            )
        ]
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=20, r=20, t=24, b=64),
        show_legend=True,
        extra={
            "legend": {
                "orientation": "h",
                "yanchor": "top",
                "y": -0.06,
                "xanchor": "center",
                "x": 0.5,
            }
        },
    )


def build_churn_distribution_donut(distribution: list[dict[str, Any]]) -> go.Figure:
    """Build a donut chart of overall Retained vs Churned customer distribution."""
    labels = [str(row["label"]) for row in distribution]
    values = [int(row["count"]) for row in distribution]
    colors = ["#16A34A" if "Retained" in lbl else "#DC2626" for lbl in labels]
    return _build_donut_chart(
        labels=labels,
        values=values,
        colors=colors,
        hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
    )


def build_risk_split_donut(risk_split: list[dict[str, Any]]) -> go.Figure:
    """Build a donut chart of Low, Medium, and High risk counts for active customers."""
    color_map = {"High": "#DC2626", "Medium": "#D97706", "Low": "#16A34A"}
    labels = [str(row["risk_band"]) for row in risk_split]
    values = [int(row["count"]) for row in risk_split]
    colors = [color_map.get(lbl, "#94A3B8") for lbl in labels]
    return _build_donut_chart(
        labels=labels,
        values=values,
        colors=colors,
        hovertemplate="<b>%{label} Risk</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
    )


def _format_bin_label(bin_item: dict[str, Any], is_currency: bool) -> str:
    lo = bin_item.get("bin_start")
    hi = bin_item.get("bin_end")
    if lo is None or hi is None:
        return str(bin_item.get("bin_label", ""))
    if is_currency:
        return f"${lo:,.0f}–${hi:,.0f}"
    return f"{lo:,.0f}–{hi:,.0f}"


def build_numeric_churn_histogram(
    bins: list[dict[str, Any]],
    xaxis_title: str,
) -> go.Figure:
    """Build a stacked histogram comparing Churned vs Retained distributions."""
    is_currency = "$" in xaxis_title or "charge" in xaxis_title.lower()
    labels = [_format_bin_label(b, is_currency=is_currency) for b in bins]
    retained = [int(b["retained"]) for b in bins]
    churned = [int(b["churned"]) for b in bins]
    totals = [r + c for r, c in zip(retained, churned)]
    max_total = max(totals) if totals else 0

    fig = go.Figure(
        data=[
            go.Bar(
                name="Retained (No)",
                x=labels,
                y=retained,
                marker_color="#2563EB",
                hovertemplate="<b>%{x}</b><br>Retained: %{y:,}<extra></extra>",
            ),
            go.Bar(
                name="Churned (Yes)",
                x=labels,
                y=churned,
                marker_color="#DC2626",
                hovertemplate="<b>%{x}</b><br>Churned: %{y:,}<extra></extra>",
            ),
        ]
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=64, r=20, t=52, b=84),
        xaxis_title=xaxis_title,
        yaxis_title="Customers",
        show_legend=True,
        extra={
            "barmode": "stack",
            "bargap": 0.14,
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.04, "x": 0},
            "xaxis": {"tickangle": -35, "type": "category"},
            "yaxis": {
                "tickformat": ",",
                "range": [0, max(10, round(max_total * 1.12))],
            },
        },
    )


def build_correlation_heatmap(columns: list[str], matrix: list[list[float]]) -> go.Figure:
    """Build an annotated Pearson correlation heatmap across numeric and engineered features."""
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=matrix,
                x=columns,
                y=columns,
                colorscale="RdBu",
                zmid=0.0,
                zmin=-1.0,
                zmax=1.0,
                text=[[f"{val:.2f}" for val in row] for row in matrix],
                texttemplate="%{text}",
                textfont=dict(size=10),
                colorbar=dict(thickness=14, len=0.88),
                hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
            )
        ]
    )
    return apply_standard_layout(
        fig,
        height=500,
        margin=dict(l=24, r=24, t=24, b=24),
        extra={
            "xaxis": {"tickangle": -35, "showgrid": False},
            "yaxis": {"autorange": "reversed", "showgrid": False},
        },
    )


def build_target_correlation_bar(top_corrs: list[dict[str, Any]]) -> go.Figure:
    """Build a horizontal bar chart of feature correlations with Churn."""
    ordered = list(reversed(top_corrs))
    features = [str(row["feature"]) for row in ordered]
    values = [float(row["correlation"]) for row in ordered]
    colors = ["#DC2626" if val >= 0 else "#2563EB" for val in values]
    labels = [f"{val:+.3f}" for val in values]

    min_val = min(values) if values else -0.5
    max_val = max(values) if values else 0.5
    x_min = min(-0.15, round(min_val * 1.32, 2))
    x_max = max(0.15, round(max_val * 1.32, 2))

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=features,
                orientation="h",
                marker_color=colors,
                text=labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color="#0F172A"),
                hovertemplate="<b>%{y}</b><br>Pearson r with Churn: %{x:.3f}<extra></extra>",
            )
        ]
    )
    return apply_standard_layout(
        fig,
        height=500,
        margin=dict(l=24, r=44, t=24, b=56),
        xaxis_title="Pearson correlation with Churn",
        yaxis_title="",
        extra={
            "bargap": 0.28,
            "xaxis": {
                "range": [x_min, x_max],
                "zeroline": True,
                "zerolinecolor": "#94A3B8",
                "zerolinewidth": 1.5,
                "showgrid": True,
                "gridcolor": "#E2E8F0",
            },
            "yaxis": {"showgrid": False, "type": "category"},
        },
    )


def build_probability_gauge(probability: float, threshold: float, risk_band: str) -> go.Figure:
    """Build a probability gauge chart showing churn score and operating threshold."""
    band_colors = {"high": "#DC2626", "medium": "#D97706", "low": "#16A34A"}
    bar_color = band_colors.get(risk_band.lower(), "#2563EB")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100.0, 2),
            number={"suffix": "%", "font": {"size": 32, "color": "#0F172A"}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickvals": [0, 20, 40, 60, 80, 100],
                    "ticksuffix": "%",
                    "tickfont": {"size": 11, "color": "#475569"},
                },
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 30], "color": "#DCFCE7"},
                    {"range": [30, 60], "color": "#FEF3C7"},
                    {"range": [60, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.75,
                    "value": round(threshold * 100.0, 2),
                },
            },
        )
    )
    return apply_standard_layout(
        fig,
        height=280,
        margin=dict(l=32, r=32, t=36, b=16),
    )


def build_roc_curve_chart(roc_data: dict[str, Any], model_name: str, roc_auc: float) -> go.Figure:
    """Build an ROC curve Plotly figure against random diagonal baseline."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=roc_data.get("fpr", []),
                y=roc_data.get("tpr", []),
                mode="lines",
                name=f"{model_name} (AUC = {roc_auc:.4f})",
                line=dict(color="#2563EB", width=3),
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
            ),
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random (AUC = 0.5000)",
                line=dict(color="#94A3B8", dash="dash", width=1.5),
            ),
        ]
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=64, r=24, t=56, b=56),
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        show_legend=True,
        extra={
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.04, "x": 0},
            "xaxis": {"range": [-0.02, 1.03]},
            "yaxis": {"range": [-0.02, 1.05]},
        },
    )


def build_pr_curve_chart(pr_data: dict[str, Any], model_name: str, pr_auc: float) -> go.Figure:
    """Build a Precision-Recall curve Plotly figure."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=pr_data.get("recall", []),
                y=pr_data.get("precision", []),
                mode="lines",
                name=f"{model_name} (PR-AUC = {pr_auc:.4f})",
                line=dict(color="#2563EB", width=3),
                hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
            )
        ]
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=64, r=24, t=56, b=56),
        xaxis_title="Recall (Churn)",
        yaxis_title="Precision (Churn)",
        show_legend=True,
        extra={
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.04, "x": 0},
            "xaxis": {"range": [-0.02, 1.03]},
            "yaxis": {"range": [-0.02, 1.05]},
        },
    )


def build_calibration_curve_chart(
    cal_data: dict[str, Any], model_name: str, brier_score: float
) -> go.Figure:
    """Build a probability calibration reliability diagram."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=cal_data.get("prob_pred", []),
                y=cal_data.get("prob_true", []),
                mode="lines+markers",
                name=f"{model_name} (Brier = {brier_score:.4f})",
                line=dict(color="#2563EB", width=2.5),
                marker=dict(size=9, color="#2563EB"),
                hovertemplate="Predicted: %{x:.3f}<br>Observed: %{y:.3f}<extra></extra>",
            ),
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect calibration",
                line=dict(color="#94A3B8", dash="dash", width=1.5),
            ),
        ]
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=64, r=24, t=56, b=56),
        xaxis_title="Mean predicted probability",
        yaxis_title="Observed churn fraction",
        show_legend=True,
        extra={
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.04, "x": 0},
            "xaxis": {"range": [-0.02, 1.03]},
            "yaxis": {"range": [-0.02, 1.05]},
        },
    )


def build_confusion_matrix_chart(cm: list[list[int]]) -> go.Figure:
    """Build an annotated 2x2 confusion matrix heatmap with adaptive text contrast."""
    labels_x = ["Predicted Retained (0)", "Predicted Churn (1)"]
    labels_y = ["Actual Retained (0)", "Actual Churn (1)"]
    flat_vals = [int(v) for row in cm for v in row]
    max_val = max(flat_vals) if flat_vals else 1

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=cm,
                x=labels_x,
                y=labels_y,
                colorscale="Blues",
                showscale=False,
                hovertemplate="%{y}<br>%{x}: %{z:,}<extra></extra>",
            )
        ]
    )
    for r_idx, row in enumerate(cm):
        for c_idx, val in enumerate(row):
            font_color = "#FFFFFF" if int(val) > (max_val * 0.5) else "#0F172A"
            fig.add_annotation(
                x=labels_x[c_idx],
                y=labels_y[r_idx],
                text=f"<b>{int(val):,}</b>",
                showarrow=False,
                font=dict(size=16, color=font_color, family="Inter, sans-serif"),
            )

    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=24, r=24, t=28, b=56),
        extra={
            "xaxis": {"tickangle": 0, "showgrid": False},
            "yaxis": {"autorange": "reversed", "showgrid": False},
        },
    )


def build_shap_importance_bar(
    importance_rows: list[dict[str, Any]],
    output_space: str,
    top_n: int = 12,
    height: int = 440,
) -> go.Figure:
    """Build a horizontal bar chart of global mean |SHAP| feature importance."""
    top_rows = list(reversed(importance_rows[:top_n]))
    labels = [str(r["label"]) for r in top_rows]
    vals = [float(r["mean_abs_shap"]) for r in top_rows]
    text_labels = [f"{v:.3f}" for v in vals]
    max_v = max(vals) if vals else 0.1
    unit = "log-odds" if output_space == "log-odds" else "probability"

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=labels,
                orientation="h",
                marker_color="#2563EB",
                text=text_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color="#0F172A"),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"Mean |SHAP|: %{{x:.4f}} {unit}<extra></extra>"
                ),
            )
        ]
    )
    return apply_standard_layout(
        fig,
        height=height,
        margin=dict(l=24, r=52, t=24, b=52),
        xaxis_title=f"Mean |SHAP value| ({unit})",
        yaxis_title="",
        extra={
            "bargap": 0.28,
            "xaxis": {"range": [0, round(max_v * 1.24, 4)]},
            "yaxis": {"showgrid": False, "type": "category"},
        },
    )


def build_shap_beeswarm_chart(
    beeswarm_points: list[dict[str, Any]],
    importance_rows: list[dict[str, Any]],
    output_space: str,
    top_n: int = 10,
    height: int = 440,
) -> go.Figure:
    """Build a Plotly beeswarm summary plot colored by normalized feature value."""
    top_labels = [str(r["label"]) for r in importance_rows[:top_n]]
    label_to_y = {lbl: idx for idx, lbl in enumerate(reversed(top_labels))}
    filtered = [pt for pt in beeswarm_points if pt["label"] in label_to_y]

    x_vals = [float(pt["shap_value"]) for pt in filtered]
    y_vals = [
        label_to_y[pt["label"]] + (((idx % 9) - 4) * 0.055)
        for idx, pt in enumerate(filtered)
    ]
    norm_colors = [float(pt["normalized_value"]) for pt in filtered]
    custom_text = [
        f"<b>{pt['label']}</b><br>Value: {pt['feature_value']}<br>SHAP: {pt['shap_value']:+.4f}"
        for pt in filtered
    ]
    unit = "log-odds" if output_space == "log-odds" else "probability"

    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="markers",
                marker=dict(
                    size=6,
                    opacity=0.78,
                    color=norm_colors,
                    colorscale=[[0.0, "#2563EB"], [0.5, "#94A3B8"], [1.0, "#DC2626"]],
                    colorbar=dict(
                        title=dict(text="Feature<br>value", font=dict(size=11)),
                        tickvals=[0.0, 1.0],
                        ticktext=["Low", "High"],
                        thickness=12,
                        len=0.75,
                    ),
                ),
                text=custom_text,
                hovertemplate="%{text}<extra></extra>",
            )
        ]
    )
    tick_vals = list(range(len(top_labels)))
    tick_text = list(reversed(top_labels))

    return apply_standard_layout(
        fig,
        height=height,
        margin=dict(l=24, r=24, t=24, b=52),
        xaxis_title=f"SHAP value ({unit}) — impact on churn score",
        yaxis_title="",
        extra={
            "xaxis": {"zeroline": True, "zerolinecolor": "#0F172A", "zerolinewidth": 1.2},
            "yaxis": {
                "tickvals": tick_vals,
                "ticktext": tick_text,
                "showgrid": True,
                "gridcolor": "#F1F5F9",
            },
        },
    )


def build_shap_dependence_chart(
    dep_data: dict[str, Any],
    output_space: str,
) -> go.Figure:
    """Build a SHAP dependence plot for one feature colored by an interaction feature."""
    x_vals = dep_data.get("feature_values", [])
    y_vals = [float(v) for v in dep_data.get("shap_values", [])]
    c_vals = dep_data.get("color_values", [])
    feat_label = str(dep_data.get("label", dep_data.get("feature", "")))
    color_label = str(dep_data.get("color_feature", "Interaction"))
    unit = "log-odds" if output_space == "log-odds" else "probability"

    is_color_num = all(isinstance(v, (int, float)) for v in c_vals) if c_vals else False
    if is_color_num:
        marker_cfg: dict[str, Any] = {
            "size": 7,
            "opacity": 0.8,
            "color": c_vals,
            "colorscale": [[0.0, "#2563EB"], [1.0, "#DC2626"]],
            "colorbar": dict(title=dict(text=color_label, font=dict(size=11)), thickness=12),
        }
    else:
        cats = sorted({str(v) for v in c_vals})
        cat_idx = {c: i for i, c in enumerate(cats)}
        marker_cfg = {
            "size": 7,
            "opacity": 0.8,
            "color": [cat_idx[str(v)] for v in c_vals],
            "colorscale": [[0.0, "#2563EB"], [0.5, "#0EA5E9"], [1.0, "#DC2626"]],
        }

    hover_text = [
        f"<b>{feat_label}: {xv}</b><br>SHAP: {yv:+.4f}<br>{color_label}: {cv}"
        for xv, yv, cv in zip(x_vals, y_vals, c_vals)
    ]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="markers",
                marker=marker_cfg,
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
            )
        ]
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=64, r=32, t=28, b=64),
        xaxis_title=feat_label,
        yaxis_title=f"SHAP value ({unit})",
        extra={
            "yaxis": {"zeroline": True, "zerolinecolor": "#94A3B8", "zerolinewidth": 1.2},
            "xaxis": {"tickangle": 0 if dep_data.get("is_numeric", True) else -20},
        },
    )


def build_shap_waterfall_chart(
    base_value: float,
    contributions: list[dict[str, Any]],
    output_space: str,
    top_n: int = 10,
) -> go.Figure:
    """Build a Plotly waterfall chart from base value through top feature attributions."""
    ordered = sorted(contributions, key=lambda c: abs(float(c["shap_value"])), reverse=True)
    shown = ordered[:top_n]
    remainder = sum(float(c["shap_value"]) for c in ordered[top_n:])

    labels: list[str] = ["Base value"]
    measures: list[str] = ["absolute"]
    values: list[float] = [round(base_value, 4)]
    text_vals: list[str] = [f"{base_value:.3f}"]

    for item in shown:
        val_display = item.get("value")
        short_val = f"={val_display}" if val_display is not None else ""
        labels.append(f"{item['label']}{short_val}")
        measures.append("relative")
        sv = round(float(item["shap_value"]), 4)
        values.append(sv)
        text_vals.append(f"{sv:+.3f}")

    if len(ordered) > top_n:
        labels.append(f"Other ({len(ordered) - top_n} features)")
        measures.append("relative")
        rem = round(remainder, 4)
        values.append(rem)
        text_vals.append(f"{rem:+.3f}")

    total_score = round(base_value + sum(float(c["shap_value"]) for c in ordered), 4)
    labels.append("Model output")
    measures.append("total")
    values.append(total_score)
    text_vals.append(f"{total_score:.3f}")

    unit = "log-odds" if output_space == "log-odds" else "probability"
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=labels,
            x=values,
            text=text_vals,
            textposition="outside",
            cliponaxis=False,
            increasing={"marker": {"color": "#DC2626"}},
            decreasing={"marker": {"color": "#2563EB"}},
            totals={"marker": {"color": "#0F172A"}},
            connector={"line": {"color": "#CBD5E1", "width": 1}},
        )
    )
    return apply_standard_layout(
        fig,
        height=460,
        margin=dict(l=24, r=56, t=24, b=56),
        xaxis_title=f"Pre-calibration model score ({unit})",
        yaxis_title="",
        extra={
            "yaxis": {"autorange": "reversed", "showgrid": False, "type": "category"},
            "xaxis": {"zeroline": True, "zerolinecolor": "#94A3B8"},
        },
    )


SEGMENT_PALETTE = [
    "#1D4ED8",
    "#DC2626",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
    "#DB2777",
    "#475569",
]


def build_elbow_chart(k_evaluation: list[dict[str, Any]], selected_k: int) -> go.Figure:
    """Build K-Means elbow curve (within-cluster SSE / inertia across k=2..8)."""
    ks = [int(item["k"]) for item in k_evaluation]
    inertias = [float(item["inertia"]) for item in k_evaluation]
    colors = ["#DC2626" if k_val == selected_k else "#1D4ED8" for k_val in ks]
    sizes = [12 if k_val == selected_k else 8 for k_val in ks]

    fig = go.Figure(
        go.Scatter(
            x=ks,
            y=inertias,
            mode="lines+markers+text",
            line=dict(color="#1D4ED8", width=2.5),
            marker=dict(color=colors, size=sizes, line=dict(color="#FFFFFF", width=1.5)),
            text=[f"{val:,.0f}" for val in inertias],
            textposition="top center",
            textfont=dict(size=10, color="#0F172A"),
            hovertemplate="k = %{x}<br>Inertia: %{y:,.1f}<extra></extra>",
        )
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=28, r=28, t=36, b=48),
        xaxis_title="Number of clusters (k)",
        yaxis_title="Within-cluster inertia (SSE)",
        extra={
            "xaxis": {"dtick": 1, "showgrid": False},
            "yaxis": {"tickformat": ",.0f"},
        },
    )


def build_silhouette_chart(k_evaluation: list[dict[str, Any]], selected_k: int) -> go.Figure:
    """Build silhouette score comparison bar/line chart across k=2..8."""
    ks = [f"k={int(item['k'])}" for item in k_evaluation]
    scores = [float(item["silhouette"]) for item in k_evaluation]
    aris = [float(item.get("stability_ari", 0.0)) for item in k_evaluation]
    colors = [
        "#059669" if int(item["k"]) == selected_k else "#93C5FD"
        for item in k_evaluation
    ]
    max_score = max(scores, default=0.5)

    fig = go.Figure(
        go.Bar(
            x=ks,
            y=scores,
            marker_color=colors,
            text=[f"{s:.3f}" for s in scores],
            textposition="outside",
            cliponaxis=False,
            customdata=aris,
            hovertemplate=(
                "%{x}<br>Silhouette: %{y:.4f}<br>Stability ARI: %{customdata:.4f}<extra></extra>"
            ),
        )
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=24, r=24, t=36, b=48),
        xaxis_title="Candidate cluster count",
        yaxis_title="Silhouette score",
        extra={
            "xaxis": {"type": "category", "showgrid": False},
            "yaxis": {"range": [0, max_score * 1.25], "tickformat": ".3f"},
        },
    )


def build_pca_cluster_scatter(
    pca_points: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    pca_variance_ratio: list[float],
) -> go.Figure:
    """Build 2D PCA cluster scatter plot preserving customer identity on hover."""
    name_by_no = {int(c["cluster_no"]): str(c["name"]) for c in clusters}
    grouped: dict[int, list[dict[str, Any]]] = {}
    for pt in pca_points:
        grouped.setdefault(int(pt["cluster_no"]), []).append(pt)

    fig = go.Figure()
    for c_no in sorted(grouped):
        pts = grouped[c_no]
        color = SEGMENT_PALETTE[c_no % len(SEGMENT_PALETTE)]
        label = name_by_no.get(c_no, f"Cluster {c_no + 1}")
        fig.add_trace(
            go.Scatter(
                x=[float(p.get("pca_1", p.get("pc1", 0.0))) for p in pts],
                y=[float(p.get("pca_2", p.get("pc2", 0.0))) for p in pts],
                mode="markers",
                name=label,
                marker=dict(color=color, size=6, opacity=0.72, line=dict(width=0)),
                customdata=[
                    [
                        p["customer_id"],
                        int(p.get("tenure", 0)),
                        float(p.get("monthly_charges", 0.0)),
                        p.get("contract", "N/A"),
                        p.get("internet_service", "N/A"),
                    ]
                    for p in pts
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (" + label + ")<br>"
                    "PC1: %{x:.2f} | PC2: %{y:.2f}<br>"
                    "Tenure: %{customdata[1]} mo<br>"
                    "Monthly: $%{customdata[2]:,.2f}<br>"
                    "Contract: %{customdata[3]}<br>"
                    "Internet: %{customdata[4]}<extra></extra>"
                ),
            )
        )

    pc1_pct = pca_variance_ratio[0] * 100.0 if len(pca_variance_ratio) >= 1 else 0.0
    pc2_pct = pca_variance_ratio[1] * 100.0 if len(pca_variance_ratio) >= 2 else 0.0
    return apply_standard_layout(
        fig,
        height=440,
        margin=dict(l=24, r=24, t=44, b=48),
        xaxis_title=f"PC1 ({pc1_pct:.1f}% variance)",
        yaxis_title=f"PC2 ({pc2_pct:.1f}% variance)",
        show_legend=True,
    )


def build_cluster_metric_bar(
    clusters: list[dict[str, Any]],
    *,
    metric_key: str,
    yaxis_title: str,
    value_format: str = "number",
    height: int = 380,
) -> go.Figure:
    """Build bar chart comparing a cluster-level metric across discovered clusters."""
    ordered = sorted(clusters, key=lambda c: int(c["cluster_no"]))
    names = [str(c["name"]) for c in ordered]
    values = [float(c.get(metric_key, 0.0)) for c in ordered]
    colors = [SEGMENT_PALETTE[int(c["cluster_no"]) % len(SEGMENT_PALETTE)] for c in ordered]

    if value_format == "currency":
        text = [f"${v:,.2f}" for v in values]
        tickformat = "$,.0f"
        hovertemplate = "%{x}<br>%{y:$,.2f}<extra></extra>"
    elif value_format == "pct":
        text = [f"{v:.1f}%" for v in values]
        tickformat = ".0f"
        hovertemplate = "%{x}<br>%{y:.2f}%<extra></extra>"
    elif value_format == "int":
        text = [f"{v:,.0f}" for v in values]
        tickformat = ",.0f"
        hovertemplate = "%{x}<br>%{y:,.0f}<extra></extra>"
    else:
        text = [f"{v:.1f}" for v in values]
        tickformat = ".1f"
        hovertemplate = "%{x}<br>%{y:.2f}<extra></extra>"

    max_val = max(values, default=1.0)
    fig = go.Figure(
        go.Bar(
            x=names,
            y=values,
            marker_color=colors,
            text=text,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=hovertemplate,
        )
    )
    yaxis_cfg: dict[str, Any] = {"range": [0, max(max_val * 1.22, 1.0)], "tickformat": tickformat}
    if value_format == "pct":
        yaxis_cfg["ticksuffix"] = "%"
    return apply_standard_layout(
        fig,
        height=height,
        margin=dict(l=24, r=24, t=36, b=48),
        xaxis_title="Customer cluster",
        yaxis_title=yaxis_title,
        extra={
            "xaxis": {"type": "category", "showgrid": False},
            "yaxis": yaxis_cfg,
        },
    )


def build_cluster_stacked_dist_bar(
    clusters: list[dict[str, Any]],
    *,
    dist_key: str,
    height: int = 380,
) -> go.Figure:
    """Build 100% stacked horizontal bar chart for categorical distributions per cluster."""
    ordered = sorted(clusters, key=lambda c: int(c["cluster_no"]))
    cluster_names = [str(c["name"]) for c in ordered]

    categories: list[str] = []
    seen: set[str] = set()
    for c in ordered:
        dist = c.get(dist_key, {}) or {}
        for cat in dist:
            if cat not in seen:
                seen.add(cat)
                categories.append(cat)

    palette = ["#1D4ED8", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444"]
    fig = go.Figure()
    for idx, cat in enumerate(categories):
        pcts = [
            float((c.get(dist_key, {}) or {}).get(cat, {}).get("pct", 0.0))
            for c in ordered
        ]
        counts = [
            int((c.get(dist_key, {}) or {}).get(cat, {}).get("count", 0))
            for c in ordered
        ]
        fig.add_trace(
            go.Bar(
                y=cluster_names,
                x=pcts,
                name=cat,
                orientation="h",
                marker_color=palette[idx % len(palette)],
                text=[f"{p:.0f}%" if p >= 12.0 else "" for p in pcts],
                textposition="inside",
                customdata=counts,
                hovertemplate=(
                    f"<b>{cat}</b><br>%{{y}}: %{{x:.1f}}% (%{{customdata:,}} customers)"
                    "<extra></extra>"
                ),
            )
        )

    return apply_standard_layout(
        fig,
        height=height,
        margin=dict(l=24, r=24, t=48, b=48),
        xaxis_title="Share of cluster (%)",
        yaxis_title="",
        show_legend=True,
        extra={
            "barmode": "stack",
            "xaxis": {"range": [0, 100], "ticksuffix": "%"},
            "yaxis": {"type": "category", "showgrid": False, "autorange": "reversed"},
        },
    )


def build_retention_rule_bar_chart(rule_counts: dict[str, int]) -> go.Figure:
    """Build horizontal bar chart of triggered retention actions grouped by rule."""
    if not rule_counts:
        return apply_standard_layout(go.Figure(), height=360, xaxis_title="Action count")

    sorted_items = sorted(rule_counts.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in sorted_items]
    counts = [int(v) for _, v in sorted_items]
    max_val = max(counts, default=1)

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=counts,
            orientation="h",
            marker_color="#1D4ED8",
            text=[f"{c:,}" for c in counts],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Triggered actions: %{x:,}<extra></extra>",
        )
    )
    return apply_standard_layout(
        fig,
        height=360,
        margin=dict(l=24, r=48, t=24, b=48),
        xaxis_title="Queued action count",
        yaxis_title="",
        extra={
            "yaxis": {"autorange": "reversed", "showgrid": False, "type": "category"},
            "xaxis": {"range": [0, max_val * 1.2], "tickformat": ",d"},
        },
    )


def build_retention_status_donut(status_counts: dict[str, int]) -> go.Figure:
    """Build donut chart summarizing retention recommendation workflow statuses."""
    status_colors = {
        "new": "#1D4ED8",
        "accepted": "#0891B2",
        "contacted": "#D97706",
        "retained": "#059669",
        "dismissed": "#64748B",
        "churned": "#DC2626",
    }
    labels = [s.title() for s in status_counts]
    values = [int(v) for v in status_counts.values()]
    colors = [status_colors.get(s.lower(), "#94A3B8") for s in status_counts]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="label+percent",
            textposition="outside",
            hovertemplate="%{label}: %{value:,} actions (%{percent})<extra></extra>",
        )
    )
    return apply_standard_layout(
        fig,
        height=360,
        margin=dict(l=24, r=24, t=36, b=40),
        show_legend=True,
    )


def build_prediction_volume_trend_chart(daily_rows: list[dict[str, Any]]) -> go.Figure:
    """Build prediction volume and high-risk count over time chart."""
    if not daily_rows:
        return apply_standard_layout(go.Figure(), height=360, xaxis_title="Date", yaxis_title="Predictions")

    dates = [str(r["date"]) for r in daily_rows]
    totals = [int(r["total"]) for r in daily_rows]
    high_risk = [int(r.get("high_risk", 0)) for r in daily_rows]
    max_val = max(totals, default=1)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=dates,
            y=totals,
            name="Total predictions",
            marker_color="#2563EB",
            text=[f"{t:,}" for t in totals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="Date: %{x}<br>Total: %{y:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=high_risk,
            name="High-risk predictions",
            mode="lines+markers",
            line=dict(color="#DC2626", width=2.5),
            marker=dict(size=8, color="#DC2626"),
            hovertemplate="Date: %{x}<br>High risk: %{y:,}<extra></extra>",
        )
    )
    return apply_standard_layout(
        fig,
        height=360,
        margin=dict(l=28, r=24, t=44, b=48),
        xaxis_title="Prediction date",
        yaxis_title="Predictions",
        show_legend=True,
        extra={
            "xaxis": {"type": "category", "showgrid": False},
            "yaxis": {"range": [0, max_val * 1.25], "tickformat": ",d"},
        },
    )


def build_probability_histogram_chart(bins: list[dict[str, Any]]) -> go.Figure:
    """Build churn probability distribution bar chart across decile buckets."""
    if not bins:
        return apply_standard_layout(go.Figure(), height=360, xaxis_title="Churn probability", yaxis_title="Predictions")

    labels = [str(b["bin_label"]) for b in bins]
    counts = [int(b["count"]) for b in bins]
    max_val = max(counts, default=1)

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=counts,
            marker_color="#0EA5E9",
            text=[f"{c:,}" if c > 0 else "0" for c in counts],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="Probability bin: %{x}<br>Predictions: %{y:,}<extra></extra>",
        )
    )
    return apply_standard_layout(
        fig,
        height=360,
        margin=dict(l=28, r=24, t=36, b=56),
        xaxis_title="Predicted churn probability band",
        yaxis_title="Predictions",
        extra={
            "xaxis": {"type": "category", "showgrid": False, "tickangle": -25},
            "yaxis": {"range": [0, max(max_val * 1.22, 1)], "tickformat": ",d"},
        },
    )


def build_model_version_volume_chart(version_rows: list[dict[str, Any]]) -> go.Figure:
    """Build horizontal bar chart showing prediction counts by model version."""
    if not version_rows:
        return apply_standard_layout(go.Figure(), height=320, xaxis_title="Predictions")

    labels = [f"{r['model_name']} ({r['model_version']})" for r in version_rows]
    counts = [int(r["count"]) for r in version_rows]
    max_val = max(counts, default=1)

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=counts,
            orientation="h",
            marker_color="#1D4ED8",
            text=[f"{c:,}" for c in counts],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Predictions: %{x:,}<extra></extra>",
        )
    )
    return apply_standard_layout(
        fig,
        height=320,
        margin=dict(l=24, r=48, t=24, b=48),
        xaxis_title="Logged predictions",
        yaxis_title="",
        extra={
            "yaxis": {"autorange": "reversed", "type": "category", "showgrid": False},
            "xaxis": {"range": [0, max_val * 1.22], "tickformat": ",d"},
        },
    )


def build_psi_drift_bar_chart(
    feature_drift: list[dict[str, Any]],
    *,
    psi_stable_max: float = 0.10,
    psi_watch_max: float = 0.25,
) -> go.Figure:
    """Build horizontal PSI drift chart per monitored feature with threshold reference lines."""
    if not feature_drift:
        return apply_standard_layout(go.Figure(), height=380, xaxis_title="PSI")

    features = [str(item["feature"]) for item in feature_drift]
    psis = [float(item["psi"]) for item in feature_drift]
    colors = [
        "#DC2626"
        if p > psi_watch_max
        else ("#D97706" if p >= psi_stable_max else "#16A34A")
        for p in psis
    ]
    max_val = max([*psis, psi_watch_max * 1.15], default=0.30)

    fig = go.Figure(
        go.Bar(
            y=features,
            x=psis,
            orientation="h",
            marker_color=colors,
            text=[f"{p:.3f}" for p in psis],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>PSI: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=psi_stable_max,
        line_dash="dot",
        line_color="#D97706",
        annotation_text="Watch (0.10)",
        annotation_position="top",
    )
    fig.add_vline(
        x=psi_watch_max,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text="Investigate (0.25)",
        annotation_position="top right",
    )
    return apply_standard_layout(
        fig,
        height=380,
        margin=dict(l=24, r=52, t=36, b=48),
        xaxis_title="Population Stability Index (PSI)",
        yaxis_title="",
        extra={
            "yaxis": {"autorange": "reversed", "type": "category", "showgrid": False},
            "xaxis": {"range": [0, max_val * 1.2], "tickformat": ".2f"},
        },
    )
