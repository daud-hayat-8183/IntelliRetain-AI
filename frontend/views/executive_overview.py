"""Page 1 — Executive Overview."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from frontend.charts import (
    COLORS,
    render_bar_chart,
    render_line_chart,
)
from frontend.components import (
    methodology_callout,
    page_header,
    probability_meter,
    render_kpi_grid,
    section_header,
)
from services.data_service import (
    format_roi,
    load_customers,
    load_executive_summary,
    load_monthly_activity_trends,
    load_snapshot_view,
    load_table,
)
from services.policy_service import allocate_population_month1

customers_all = load_customers()
snap22 = load_snapshot_view(22)
exec_summary = load_executive_summary()
trends = load_monthly_activity_trends()
budget_summary_tbl = load_table("budget_financial_summary")

active_budget = float(st.session_state.get("active_budget_pkr", 500_000))
alloc_m1 = allocate_population_month1(budget=active_budget, cost_factor=1.0, policy_name="q_learning")

# Match saved 6-month executive summary scenario where available
scenario_key = (
    "base (PKR 500k)"
    if int(active_budget) == 500_000
    else ("budget -40% (PKR 300k)" if int(active_budget) == 300_000 else "stress: tight cap (PKR 13,000)")
)
scen_data = exec_summary["scenarios"].get(scenario_key, exec_summary["scenarios"]["base (PKR 500k)"])
q_scen = scen_data["q_learning"]
sms_scen = scen_data["sms_high_risk"]

n_total_hist = len(customers_all)
n_eval_22 = len(snap22)
risk_counts = snap22["risk_label"].value_counts()
n_high = int(risk_counts.get("high", 0))
n_med = int(risk_counts.get("medium", 0))
n_low = int(risk_counts.get("low", 0))
avg_churn = float(snap22["p_churn"].mean())
avg_purchase = float(snap22["p_purchase"].mean())

n_intervene = int((alloc_m1["action"] != "wait").sum())
m1_spend = float(alloc_m1["cost"].sum())
m1_remaining = max(0.0, active_budget - m1_spend)
m1_util = (m1_spend / active_budget) if active_budget > 0 else 0.0

page_header(
    "Executive Overview",
    "Portfolio health across the historical Online Retail II dataset and the latest evaluated prediction snapshot (Month 22 — Sep 2011), paired with budget-constrained Q-learning retention projections.",
    pills=[
        (f"Dataset: {n_total_hist:,} customers", "info"),
        (f"Evaluated Snapshot 22: {n_eval_22:,}", "indigo"),
        (f"Monthly Cap: PKR {active_budget:,.0f}", "success"),
    ],
)

# Top Hero KPI Grid — clearly distinguishing historical totals vs Snapshot 22 vs simulated PKR outcomes
render_kpi_grid(
    [
        {
            "label": "Total Historical Customers (24m)",
            "value": f"{n_total_hist:,}",
            "sub": f"{n_eval_22:,} eligible at Snapshot 22",
            "accent": "cyan",
            "pill": ("Historical", "info"),
        },
        {
            "label": "High-Risk Customers (Snapshot 22)",
            "value": f"{n_high:,}",
            "sub": f"{n_high / n_eval_22:.1%} high · {n_med:,} med · {n_low:,} low",
            "accent": "danger",
            "pill": ("p ≥ 0.60", "danger"),
        },
        {
            "label": "Mean Churn / Purchase Prob.",
            "value": f"{avg_churn:.1%} / {avg_purchase:.1%}",
            "sub": "Decision Tree (churn) · RF (purchase)",
            "accent": "warning",
            "pill": ("Locked Test", "indigo"),
        },
        {
            "label": "Month-1 Interventions Allocated",
            "value": f"{n_intervene:,}",
            "sub": f"PKR {m1_spend:,.0f} spent · PKR {m1_remaining:,.0f} left",
            "accent": "success",
            "pill": (f"{m1_util:.1%} utilized", "success"),
        },
        {
            "label": "6-Month Simulated Net Benefit (Q)",
            "value": f"PKR {q_scen['net_benefit']:,.0f}",
            "sub": f"ROI {format_roi(q_scen['ROI_%'])} · 20 paired runs",
            "accent": "success",
            "pill": ("Simulated", "warning"),
        },
    ]
)

# Row 1: Risk, Segment, and HMM Engagement State Distributions
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(key="lg_chart_exec_risk"):
        section_header(
            "Churn risk distribution",
            "Derived from churn probability cuts (<0.30, 0.30–0.60, ≥0.60).",
        )
        risk_df = pd.DataFrame(
            {
                "Risk Tier": ["Low (<0.30)", "Medium (0.30–0.60)", "High (≥0.60)"],
                "Customers": [n_low, n_med, n_high],
            }
        )
        render_bar_chart(
            risk_df,
            x="Risk Tier",
            y="Customers",
            y_name="Customers",
            per_bar_colors=[COLORS["success"], COLORS["warning"], COLORS["danger"]],
            height=265,
            key="exec_risk_bar",
            alt="Snapshot 22 customer count by churn risk tier, concentrated in High risk",
        )

with c2:
    with st.container(key="lg_chart_exec_seg"):
        section_header(
            "Customer segment distribution",
            "PCA (6 PCs) + K-Means (K=5) business segments at Snapshot 22.",
        )
        seg_df = (
            snap22.groupby("segment_label", as_index=False)
            .size()
            .rename(columns={"segment_label": "Segment", "size": "Customers"})
            .sort_values("Customers", ascending=True)
        )
        render_bar_chart(
            seg_df,
            x="Segment",
            y="Customers",
            horizontal=True,
            y_name="Customers",
            colors=[COLORS["cyan"]],
            height=265,
            key="exec_seg_bar",
            alt="Snapshot 22 customer counts across the five K-Means business segments",
        )

with c3:
    with st.container(key="lg_chart_exec_hmm"):
        section_header(
            "HMM hidden engagement states",
            "Online forward-filtered states (distinct from churn risk tiers).",
        )
        hmm_counts = snap22["hmm_state"].value_counts()
        hmm_df = pd.DataFrame(
            {
                "State": ["Engaged", "Neutral", "At-Risk"],
                "Customers": [
                    int(hmm_counts.get("engaged", 0)),
                    int(hmm_counts.get("neutral", 0)),
                    int(hmm_counts.get("at_risk", 0)),
                ],
            }
        )
        render_bar_chart(
            hmm_df,
            x="State",
            y="Customers",
            y_name="Customers",
            per_bar_colors=[COLORS["success"], COLORS["info"], COLORS["danger"]],
            height=265,
            key="exec_hmm_bar",
            alt="Snapshot 22 customers grouped by inferred HMM engagement state",
        )

st.space("small")

# Row 2: Churn Probability Distribution & 24-Month Historical Activity Trend
left, right = st.columns([1.05, 1.35])
with left:
    with st.container(key="lg_chart_exec_prob_dist"):
        section_header(
            "Churn probability distribution",
            "Predicted churn probabilities across all 5,435 Snapshot 22 customers.",
        )
        bins = np.linspace(0.0, 1.0, 11)
        counts, edges = np.histogram(snap22["p_churn"].values, bins=bins)
        hist_df = pd.DataFrame(
            {
                "Range": [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(counts))],
                "Customers": counts.astype(int),
            }
        )
        bar_cols = [
            COLORS["success"] if edges[i + 1] <= 0.301 else (COLORS["warning"] if edges[i + 1] <= 0.601 else COLORS["danger"])
            for i in range(len(counts))
        ]
        render_bar_chart(
            hist_df,
            x="Range",
            y="Customers",
            x_name="p(churn)",
            y_name="Customers",
            per_bar_colors=bar_cols,
            height=295,
            key="exec_prob_hist",
            alt="Histogram of predicted churn probabilities across ten decile bins",
        )

with right:
    with st.container(key="lg_chart_exec_activity"):
        section_header(
            "24-month customer activity & revenue trajectory",
            "Historical Online Retail II monthly active buyers and sales revenue (GBP).",
        )
        trend_plot = trends[["month_label", "active_customers", "total_returns"]].rename(
            columns={"month_label": "Month", "active_customers": "Active Buyers", "total_returns": "Return Events"}
        )
        render_line_chart(
            trend_plot,
            x="Month",
            y=["Active Buyers", "Return Events"],
            y_name="Monthly Count",
            area=True,
            colors=[COLORS["cyan"], COLORS["indigo"]],
            height=295,
            key="exec_trend_line",
            mark_x="Sep 2011",
            mark_label="Snap 22",
            alt="Monthly active purchasing customers and return events from Dec 2009 to Nov 2011",
        )

st.space("small")

# Row 3: Budget Utilization & Retention Policy Comparison (Simulated)
b_left, b_right = st.columns([1.0, 1.4])
with b_left:
    with st.container(key="lg_chart_exec_budget"):
        section_header(
            f"Month-1 budget utilization ({scenario_key})",
            "Greedy ratio-ranked Q-learning allocation across 5,435 customers.",
        )
        probability_meter(
            "Monthly cap utilized (Month 1)",
            m1_util,
            color=COLORS["cyan"] if m1_util < 0.85 else COLORS["warning"],
            right_text=f"PKR {m1_spend:,.0f} / PKR {active_budget:,.0f} ({m1_util:.1%})",
        )
        act_counts = (
            alloc_m1.groupby("action", as_index=False)
            .agg(Customers=("customer_id", "count"), Spend_PKR=("cost", "sum"))
            .sort_values("Customers", ascending=False)
        )
        st.dataframe(
            act_counts,
            hide_index=True,
            height=215,
            column_config={
                "action": st.column_config.TextColumn("Action"),
                "Customers": st.column_config.NumberColumn("Customers", format="%d"),
                "Spend_PKR": st.column_config.NumberColumn("Month-1 Spend (PKR)", format="%,.0f"),
            },
            alt="Month-1 customer action counts and PKR spend under the selected budget",
        )

with b_right:
    with st.container(key="lg_chart_exec_policy_cmp"):
        section_header(
            "6-month simulated policy comparison",
            "20 paired runs (identical seeds & starting risks). Financial values are simulator outputs.",
        )
        pol_df = budget_summary_tbl[budget_summary_tbl["scenario"] == scenario_key].copy()
        pol_df["Policy"] = pol_df["policy"].map(
            {"q_learning": "Q-Learning (Budgeted)", "sms_high_risk": "SMS High-Risk", "wait": "Wait Baseline"}
        )
        pol_plot = pol_df[["Policy", "net_benefit", "spend"]].rename(
            columns={"net_benefit": "6m Net Benefit (PKR)", "spend": "6m Spend (PKR)"}
        )
        render_bar_chart(
            pol_plot,
            x="Policy",
            y=["6m Net Benefit (PKR)", "6m Spend (PKR)"],
            y_name="PKR (Simulated)",
            colors=[COLORS["success"], COLORS["indigo"]],
            height=285,
            key="exec_pol_bar",
            alt="Comparison of 6-month simulated net benefit and spend across Q-Learning, SMS High-Risk, and Wait",
        )

# Concise data-backed insights & methodological transparency
if int(active_budget) >= 300_000:
    insight_body = (
        f"Under {scenario_key}, the monthly budget cap is non-binding (Month-1 Q-Learning spends PKR {m1_spend:,.0f}, "
        f"identical for PKR 500k and PKR 300k). Over 6 simulated months, Q-Learning delivers higher ROI "
        f"({format_roi(q_scen['ROI_%'])} vs. {format_roi(sms_scen['ROI_%'])} for SMS-to-High-Risk), while SMS-to-High-Risk "
        f"generates higher total net benefit (PKR {sms_scen['net_benefit']:,.0f} vs. PKR {q_scen['net_benefit']:,.0f}) because "
        "ratio-ranked Q-Learning selects cheaper email nudges first. Switch to the 13k Stress cap in the sidebar to see "
        "Q-Learning outperform SMS in both net benefit and ROI when budget binds."
    )
else:
    insight_body = (
        f"Under the binding tight cap ({scenario_key}), Q-Learning outperforms SMS-to-High-Risk in BOTH simulated "
        f"6-month net benefit (PKR {q_scen['net_benefit']:,.0f} vs. PKR {sms_scen['net_benefit']:,.0f}, winning 20/20 paired runs) "
        f"and ROI ({format_roi(q_scen['ROI_%'])} vs. {format_roi(sms_scen['ROI_%'])}) by allocating PKR 10 emails to high-risk accounts."
    )

methodology_callout(
    "Key Policy Insight & Simulation Caveat",
    insight_body + " All PKR financial outcomes are simulator-generated under Data Dictionary assumptions, not causal historical evidence.",
    variant="info",
)
