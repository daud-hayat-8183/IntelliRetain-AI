"""Page 2 — Customer Explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.charts import COLORS, render_line_chart
from frontend.components import (
    methodology_callout,
    page_header,
    probability_meter,
    render_kpi_grid,
    risk_badge_html,
    section_header,
)
from services.data_service import (
    format_month,
    get_customer_timeline,
    load_snapshot_view,
)
from services.policy_service import allocate_population_month1

active_budget = float(st.session_state.get("active_budget_pkr", 500_000))

page_header(
    "Customer Explorer",
    "Filter the customer population, inspect individual behavioral records and HMM engagement histories, and review full-population budget-constrained retention recommendations.",
    pills=[
        (f"Policy Cap: PKR {active_budget:,.0f}/mo", "info"),
        ("Joined strictly on (customer_id, snapshot)", "indigo"),
    ],
)

# Filter Bar in Floating Control Glass
with st.container(key="lg_ctrl_explorer_filters"):
    f1, f2, f3, f4 = st.columns([1.0, 1.2, 1.3, 1.2])
    with f1:
        snap_options = [22, 21, 18, 16, 14, 12, 10, 8, 6]
        default_snap = st.session_state.get("selected_snapshot", 22)
        if default_snap not in snap_options:
            default_snap = 22
        selected_snap = st.selectbox(
            "Snapshot month",
            options=snap_options,
            index=snap_options.index(default_snap),
            format_func=lambda s: f"Snap {s} ({format_month(s)}){' · Latest Test' if s == 22 else (' · Test' if s == 21 else ' · Historical')}",
        )
        st.session_state.selected_snapshot = selected_snap

    snap_df = load_snapshot_view(selected_snap)
    # Full-population allocation for Snapshot 22 under the active budget cap (never individual-only!)
    alloc_full = allocate_population_month1(budget=active_budget, cost_factor=1.0, policy_name="q_learning")
    alloc_lookup = alloc_full.set_index("customer_id")

    with f2:
        risk_filter = st.multiselect(
            "Churn risk tier",
            options=["high", "medium", "low"],
            default=[],
            format_func=lambda r: r.title(),
            placeholder="All risk tiers",
        )
    with f3:
        seg_options = sorted(snap_df["segment_label"].dropna().unique().tolist())
        seg_filter = st.multiselect(
            "Business segment",
            options=seg_options,
            default=[],
            placeholder="All segments",
        )
    with f4:
        hmm_filter = st.multiselect(
            "HMM engagement state",
            options=["engaged", "neutral", "at_risk"],
            default=[],
            format_func=lambda s: s.replace("_", "-").title(),
            placeholder="All HMM states",
        )

    r1, r2, r3 = st.columns([1.2, 1.2, 1.2])
    with r1:
        churn_rng = st.slider("Churn probability range", 0.0, 1.0, (0.0, 1.0), 0.05)
    with r2:
        purch_rng = st.slider("Purchase probability range", 0.0, 1.0, (0.0, 1.0), 0.05)
    with r3:
        id_query = st.text_input(
            "Search customer ID",
            value="",
            placeholder="e.g. 15098…",
            help="Filter the selector by partial or exact Customer ID.",
        )

# Apply filters cleanly
filtered = snap_df.copy()
if risk_filter:
    filtered = filtered[filtered["risk_label"].isin(risk_filter)]
if seg_filter:
    filtered = filtered[filtered["segment_label"].isin(seg_filter)]
if hmm_filter:
    filtered = filtered[filtered["hmm_state"].isin(hmm_filter)]
filtered = filtered[
    filtered["p_churn"].between(churn_rng[0], churn_rng[1])
    & filtered["p_purchase"].between(purch_rng[0], purch_rng[1])
]
if id_query.strip():
    q = id_query.strip()
    filtered = filtered[filtered["customer_id"].astype(str).str.contains(q, case=False, na=False)]

if filtered.empty:
    st.warning("No customers match the current filter combination. Clear one or more filters to inspect records.")
    st.stop()

# Customer selector synced with session state
avail_ids = filtered["customer_id"].tolist()
current_cid = st.session_state.get("selected_customer_id", 15098)
if current_cid not in avail_ids:
    current_cid = avail_ids[0]

sel_col1, sel_col2 = st.columns([1.8, 1.2], vertical_alignment="bottom")
with sel_col1:
    chosen_cid = st.selectbox(
        f"Select customer ({len(avail_ids):,} matching in Snapshot {selected_snap})",
        options=avail_ids,
        index=avail_ids.index(current_cid),
        format_func=lambda cid: f"Customer {cid}",
    )
    st.session_state.selected_customer_id = int(chosen_cid)
with sel_col2:
    csv_bytes = filtered[
        [
            "customer_id",
            "country",
            "segment_label",
            "hmm_state",
            "risk_label",
            "p_churn",
            "p_purchase",
            "recency",
            "freq_6m",
            "monetary_6m",
            "returns_all",
            "tenure",
        ]
    ].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export filtered cohort CSV",
        data=csv_bytes,
        file_name=f"intelliretain_snapshot_{selected_snap}_cohort.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )

# Selected customer record (pre-prediction features & probabilities only—no future y_* targets!)
crow = filtered[filtered["customer_id"] == chosen_cid].iloc[0]
timeline = get_customer_timeline(chosen_cid)

if selected_snap != 22:
    methodology_callout(
        "Historical Snapshot Notice",
        f"You are inspecting Snapshot {selected_snap} ({format_month(selected_snap)}). Predictions are scored strictly from "
        "months 1..t without future labels. Policy recommendations below always reference the active Month-22 full-population "
        "budget allocation when available.",
        variant="warning",
    )

# Selected Customer Top KPI Strip
render_kpi_grid(
    [
        {
            "label": "Selected Customer",
            "value": f"ID {int(chosen_cid)}",
            "sub": f"{crow.get('country', 'Unknown')} · Tenure {int(crow['tenure'])} mo",
            "accent": "cyan",
            "pill": (str(crow["segment_label"]), "indigo"),
        },
        {
            "label": "Predicted Churn Probability",
            "value": f"{float(crow['p_churn']):.1%}",
            "sub": f"Risk tier: {str(crow['risk_label']).title()} (cutoff 0.30 / 0.60)",
            "accent": "danger" if crow["risk_label"] == "high" else ("warning" if crow["risk_label"] == "medium" else "success"),
        },
        {
            "label": "Predicted Purchase Prob. (t+1)",
            "value": f"{float(crow['p_purchase']):.1%}",
            "sub": "Random Forest purchase model",
            "accent": "cyan",
        },
        {
            "label": "Historical Spend (All / 6m)",
            "value": f"GBP {float(crow['monetary_all']):,.0f}",
            "sub": f"6m: GBP {float(crow['monetary_6m']):,.0f} · AOV: GBP {float(crow['avg_order_value']):,.0f}",
            "accent": "success",
        },
        {
            "label": "Activity & Returns",
            "value": f"{int(crow['freq_all'])} orders",
            "sub": f"Recency {int(crow['recency'])} mo · {int(crow['returns_all'])} returns ({float(crow['return_rate']):.1%})",
            "accent": "warning",
        },
    ]
)

# Profile Details + Full-Population Recommended Action Card
p_left, p_right = st.columns([1.2, 1.0])
with p_left:
    with st.container(key="lg_chart_cust_profile"):
        section_header(
            "Behavioral profile & HMM engagement posteriors",
            f"Filtered probabilities at Snapshot {selected_snap} ({format_month(selected_snap)}) using months 1–{selected_snap} only.",
        )
        st.html(
            f'<div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.75rem;">'
            f'{risk_badge_html(crow["risk_label"])}'
            f'{risk_badge_html(crow["hmm_state"])}'
            f'<span class="ir-pill ir-pill--indigo">{crow["segment_label"]}</span>'
            f"</div>"
        )
        probability_meter("HMM P(Engaged)", float(crow["hmm_engaged"]), color=COLORS["success"])
        probability_meter("HMM P(Neutral)", float(crow["hmm_neutral"]), color=COLORS["info"])
        probability_meter("HMM P(At-Risk)", float(crow["hmm_at_risk"]), color=COLORS["danger"])

        detail_tbl = pd.DataFrame(
            {
                "Metric": [
                    "Orders (3m / 6m / All)",
                    "Active months (last 6m)",
                    "Visit trend (3m vs prior 3m)",
                    "Revenue trend (3m vs prior 3m)",
                    "Returns (3m / 6m / All)",
                    "HMM log-likelihood / month",
                ],
                "Value": [
                    f"{int(crow['freq_3m'])} / {int(crow['freq_6m'])} / {int(crow['freq_all'])}",
                    f"{int(crow['active_months_6'])} / 6",
                    f"{float(crow['visit_trend']):+.2f} orders/mo",
                    f"GBP {float(crow['revenue_trend']):+,.2f}/mo",
                    f"{int(crow['returns_3m'])} / {int(crow['returns_6m'])} / {int(crow['returns_all'])}",
                    f"{float(crow['hmm_loglik_pm']):.3f}",
                ],
            }
        )
        st.dataframe(detail_tbl, hide_index=True, height=238, alt="Selected customer behavioral metrics table")

with p_right:
    with st.container(key="lg_metric_cust_action"):
        section_header(
            "Budget-constrained retention recommendation",
            f"Derived from full-population Q-learning allocation (5,435 customers, cap PKR {active_budget:,.0f}/mo).",
        )
        if int(chosen_cid) in alloc_lookup.index:
            arow = alloc_lookup.loc[int(chosen_cid)]
            act_name = str(arow["action"]).upper()
            act_cost = float(arow["cost"])
            exp_incr = float(arow["exp_incremental_contribution_1step"])
            exp_net = float(arow["exp_net_1step"])
            q_adv = float(arow["q_advantage"])

            act_variant = "success" if act_name != "WAIT" else "info"
            st.html(
                f"""
                <div style="margin:0.4rem 0 0.9rem;">
                  <div style="font-size:0.78rem;color:#9AAEC5;">Recommended Month-1 Action</div>
                  <div style="display:flex;align-items:center;gap:0.65rem;margin-top:0.25rem;">
                    <span style="font-family:var(--ir-font-display);font-size:1.75rem;font-weight:700;color:#EAF2FC;">{act_name}</span>
                    <span class="ir-pill ir-pill--{act_variant}">Cost: PKR {act_cost:,.0f}</span>
                  </div>
                </div>
                """
            )
            action_df = pd.DataFrame(
                {
                    "Simulated Metric (PKR)": [
                        "Intervention unit cost",
                        "Expected 1-step incremental contribution",
                        "Expected 1-step net benefit",
                        "Discounted Q-advantage over waiting",
                    ],
                    "Amount": [
                        f"PKR {act_cost:,.2f}",
                        f"PKR {exp_incr:,.2f}",
                        f"PKR {exp_net:,.2f}",
                        f"PKR {q_adv:,.2f}",
                    ],
                }
            )
            st.dataframe(action_df, hide_index=True, height=180, alt="Recommended retention action financial breakdown")
            st.caption(
                "Note: Historical spend above is in source-dataset GBP; intervention costs and expected benefits "
                "are simulator-generated in PKR under Data Dictionary assumptions."
            )
        else:
            st.info("This customer is not part of the Snapshot 22 allocation cohort.")

st.space("small")

# Full 24-Month Behavioral Timeline & HMM Trajectory
if timeline.get("found"):
    beh_df = timeline["behavior"]
    t_left, t_right = st.columns(2)
    with t_left:
        with st.container(key="lg_chart_cust_beh"):
            section_header(
                f"24-month activity timeline — Customer {int(chosen_cid)}",
                "Observed monthly invoices (visits) and return/cancellation events.",
            )
            beh_plot = beh_df[["month_label", "visits", "returns"]].rename(
                columns={"month_label": "Month", "visits": "Invoices", "returns": "Returns"}
            )
            render_line_chart(
                beh_plot,
                x="Month",
                y=["Invoices", "Returns"],
                y_name="Count",
                area=True,
                colors=[COLORS["cyan"], COLORS["danger"]],
                height=280,
                key="cust_beh_line",
                mark_x=format_month(selected_snap),
                mark_label=f"Snap {selected_snap}",
                alt=f"Monthly invoices and returns for customer {int(chosen_cid)} across 24 months",
            )
    with t_right:
        with st.container(key="lg_chart_cust_hmm"):
            section_header(
                f"HMM engagement trajectory — Customer {int(chosen_cid)}",
                "Forward-filtered posteriors P(state_t | obs_1..t) from first active month onward.",
            )
            hmm_plot = beh_df[["month_label", "p_engaged", "p_neutral", "p_at_risk"]].rename(
                columns={
                    "month_label": "Month",
                    "p_engaged": "P(Engaged)",
                    "p_neutral": "P(Neutral)",
                    "p_at_risk": "P(At-Risk)",
                }
            )
            render_line_chart(
                hmm_plot,
                x="Month",
                y=["P(Engaged)", "P(Neutral)", "P(At-Risk)"],
                y_name="Posterior Prob.",
                y_min=0.0,
                y_max=1.0,
                colors=[COLORS["success"], COLORS["info"], COLORS["danger"]],
                height=280,
                key="cust_hmm_line",
                mark_x=format_month(selected_snap),
                mark_label=f"Snap {selected_snap}",
                alt=f"HMM forward-filtered engagement probabilities for customer {int(chosen_cid)}",
            )

# Cohort Table
with st.container(key="lg_chart_cust_cohort"):
    section_header(
        "Filtered customer cohort",
        f"Showing {len(filtered):,} customers in Snapshot {selected_snap}. Sort or search directly in the grid.",
    )
    display_cols = [
        "customer_id",
        "country",
        "segment_label",
        "risk_label",
        "hmm_state",
        "p_churn",
        "p_purchase",
        "recency",
        "freq_6m",
        "monetary_6m",
        "returns_all",
    ]
    st.dataframe(
        filtered[display_cols],
        hide_index=True,
        height=310,
        column_config={
            "customer_id": st.column_config.NumberColumn("Customer ID", format="%d", pinned=True),
            "country": st.column_config.TextColumn("Country"),
            "segment_label": st.column_config.TextColumn("Business Segment"),
            "risk_label": st.column_config.TextColumn("Risk Tier"),
            "hmm_state": st.column_config.TextColumn("HMM State"),
            "p_churn": st.column_config.ProgressColumn("p(Churn)", min_value=0.0, max_value=1.0, format="%.3f"),
            "p_purchase": st.column_config.ProgressColumn("p(Purchase)", min_value=0.0, max_value=1.0, format="%.3f"),
            "recency": st.column_config.NumberColumn("Recency (mo)", format="%d"),
            "freq_6m": st.column_config.NumberColumn("Orders (6m)", format="%d"),
            "monetary_6m": st.column_config.NumberColumn("Spend 6m (GBP)", format="%,.2f"),
            "returns_all": st.column_config.NumberColumn("Returns", format="%d"),
        },
        alt="Filtered customer cohort table with risk scores, segments, and behavioral features",
    )
