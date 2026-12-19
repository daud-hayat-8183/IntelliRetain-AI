"""Page 8 — Budget & Financial Simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import ir_policy as PL
from frontend.charts import (
    COLORS,
    render_bar_chart,
    render_boxplot,
)
from frontend.components import (
    methodology_callout,
    page_header,
    probability_meter,
    render_kpi_grid,
    section_header,
)
from services.data_service import format_roi, load_table
from services.financial_service import run_paired_scenario
from services.policy_service import allocate_population_month1

saved_summary = load_table("budget_financial_summary")
saved_paired = load_table("budget_paired_differences")

page_header(
    "Budget & Financial Simulation",
    "Interactive 6-month paired Monte Carlo retention simulator built on `ir_policy.py` and `starter.simulate()`. Enforce monthly caps, compare policies on identical seeds, and export customer allocations.",
    pills=[
        ("Default Cap: PKR 500,000/mo", "info"),
        ("-40% Scenario: PKR 300,000/mo", "indigo"),
        ("All Financial Figures Simulated", "warning"),
    ],
)

# Initialize simulator defaults cleanly in session state
if "sim_budget" not in st.session_state:
    st.session_state.sim_budget = int(st.session_state.get("active_budget_pkr", 500_000))
if "sim_n_runs" not in st.session_state:
    st.session_state.sim_n_runs = 20
if "sim_seed" not in st.session_state:
    st.session_state.sim_seed = 5000
if "sim_costs" not in st.session_state:
    st.session_state.sim_costs = {act: float(c) for act, c in zip(PL.ACTIONS, PL.COST)}
if "sim_policy_focus" not in st.session_state:
    st.session_state.sim_policy_focus = "q_learning"

# Quick Scenario Preset Buttons (outside form so one click populates presets)
with st.container(key="lg_ctrl_sim_presets"):
    st.caption("Quick scenario presets (loads parameters below; click **Run Simulation** to execute):")
    p_cols = st.columns(5)
    if p_cols[0].button("Base · PKR 500k", width="stretch"):
        st.session_state.sim_budget = 500_000
        st.session_state.sim_costs = {act: float(c) for act, c in zip(PL.ACTIONS, PL.COST)}
        st.rerun()
    if p_cols[1].button("Budget -40% · 300k", width="stretch"):
        st.session_state.sim_budget = 300_000
        st.session_state.sim_costs = {act: float(c) for act, c in zip(PL.ACTIONS, PL.COST)}
        st.rerun()
    if p_cols[2].button("Tight Cap · 13k", width="stretch"):
        st.session_state.sim_budget = 13_000
        st.session_state.sim_costs = {act: float(c) for act, c in zip(PL.ACTIONS, PL.COST)}
        st.rerun()
    if p_cols[3].button("Cost Shock ×1.5", width="stretch"):
        st.session_state.sim_budget = 500_000
        st.session_state.sim_costs = {act: float(c * 1.5) for act, c in zip(PL.ACTIONS, PL.COST)}
        st.rerun()
    if p_cols[4].button("Zero Budget · 0", width="stretch"):
        st.session_state.sim_budget = 0
        st.session_state.sim_costs = {act: float(c) for act, c in zip(PL.ACTIONS, PL.COST)}
        st.rerun()

# Main Simulation Control Form — prevents rerunning 20-run Monte Carlo on every widget change
with st.container(key="lg_ctrl_sim_form"):
    with st.form("financial_simulator_form", border=False):
        section_header(
            "Scenario & intervention cost controls",
            "Configure monthly budget cap, evaluation precision, random seed, and per-action unit costs (PKR).",
        )
        r1c1, r1c2, r1c3, r1c4 = st.columns([1.3, 1.1, 0.9, 1.1])
        with r1c1:
            budget_input = st.number_input(
                "Monthly retention budget (PKR)",
                min_value=0,
                max_value=5_000_000,
                value=int(st.session_state.sim_budget),
                step=5_000,
                help="Hard monthly spending cap, reset each month over the 6-month horizon.",
            )
        with r1c2:
            eval_mode = st.selectbox(
                "Paired simulation runs",
                options=[20, 5, 30],
                index=[20, 5, 30].index(st.session_state.sim_n_runs) if st.session_state.sim_n_runs in [20, 5, 30] else 0,
                format_func=lambda n: (
                    "20 paired runs (Formal Evaluation)"
                    if n == 20
                    else ("5 paired runs (Quick Preview)" if n == 5 else "30 paired runs (High Precision)")
                ),
            )
        with r1c3:
            seed_input = st.number_input(
                "Base RNG seed",
                min_value=0,
                max_value=999999,
                value=int(st.session_state.sim_seed),
                step=1,
            )
        with r1c4:
            focus_pol = st.selectbox(
                "Inspect Month-1 allocation for",
                options=["q_learning", "sms_high_risk", "wait"],
                index=["q_learning", "sms_high_risk", "wait"].index(st.session_state.sim_policy_focus),
                format_func=lambda p: {"q_learning": "Q-Learning (Budgeted)", "sms_high_risk": "SMS High-Risk", "wait": "Wait Baseline"}[p],
            )

        st.caption("Intervention unit costs in PKR (Wait is fixed at PKR 0):")
        cc = st.columns(5)
        cost_inputs: dict[str, float] = {"wait": 0.0}
        for idx, act in enumerate(PL.ACTIONS[1:]):
            with cc[idx]:
                cost_inputs[act] = float(
                    st.number_input(
                        f"{act.title()} cost",
                        min_value=0.0,
                        max_value=10_000.0,
                        value=float(st.session_state.sim_costs.get(act, PL.COST[idx + 1])),
                        step=5.0,
                        key=f"form_cost_{act}",
                    )
                )

        submitted = st.form_submit_button(
            "Run Financial Simulation",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )
        if submitted:
            st.session_state.sim_budget = int(budget_input)
            st.session_state.sim_n_runs = int(eval_mode)
            st.session_state.sim_seed = int(seed_input)
            st.session_state.sim_costs = cost_inputs
            st.session_state.sim_policy_focus = focus_pol
            st.session_state.active_budget_pkr = int(budget_input)

# Execute cached paired simulation for active scenario
active_budget = float(st.session_state.sim_budget)
active_n_runs = int(st.session_state.sim_n_runs)
active_seed = int(st.session_state.sim_seed)
active_costs = dict(st.session_state.sim_costs)
active_focus = str(st.session_state.sim_policy_focus)

is_base_costs = all(np.isclose(active_costs[a], PL.COST[i]) for i, a in enumerate(PL.ACTIONS))
custom_items = None if is_base_costs else tuple((a, float(active_costs[a])) for a in PL.ACTIONS)

with st.spinner(f"Running {active_n_runs} paired 6-month simulations across 5,435 customers…"):
    sim = run_paired_scenario(
        budget=active_budget,
        cost_factor=1.0,
        custom_costs_items=custom_items,
        n_runs=active_n_runs,
        base_seed=active_seed,
    )
    alloc_m1 = allocate_population_month1(
        budget=active_budget,
        cost_factor=1.0,
        custom_costs=None if is_base_costs else active_costs,
        policy_name=active_focus,
    )

# Explicit warning whenever costs are modified from original Q-table training costs
if sim["costs_modified"]:
    methodology_callout(
        "Approximate Q-Value Cost Adjustment Active",
        "You modified intervention costs from the base training catalog [0, 10, 25, 500, 750, 1000] PKR. "
        "Consistent with `ir_policy.advantage()`, Q-values are adjusted via immediate-reward shifting "
        "(Q_adj(s,a) = Q(s,a) + BASE_COST[a] − new_cost[a]) while holding the continuation policy fixed—the Q-table was NOT retrained under these costs.",
        variant="warning",
    )

if active_n_runs < 20:
    methodology_callout(
        "Quick Preview Mode",
        f"Displaying a {active_n_runs}-run preview for rapid exploration. Switch to **20 paired runs (Formal Evaluation)** for formal reporting.",
        variant="warning",
    )

# Extract key numbers for focused policy & Q-learning
summ = sim["summary_df"]
q_row = summ[summ["policy"] == "q_learning"].iloc[0]
sms_row = summ[summ["policy"] == "sms_high_risk"].iloc[0]
m1_spend = float(alloc_m1["cost"].sum())
m1_rem = max(0.0, active_budget - m1_spend)
m1_util = (m1_spend / active_budget) if active_budget > 0 else 0.0
m1_exp_incr = float(alloc_m1["exp_incremental_contribution_1step"].sum())
m1_exp_net = float(alloc_m1["exp_net_1step"].sum())

render_kpi_grid(
    [
        {
            "label": "Monthly Cap & Month-1 Spend",
            "value": f"PKR {m1_spend:,.0f}",
            "sub": f"Cap: PKR {active_budget:,.0f} · Left: PKR {m1_rem:,.0f} ({m1_util:.1%})",
            "accent": "cyan",
        },
        {
            "label": "Month-1 Expected 1-Step Net Benefit",
            "value": f"PKR {m1_exp_net:,.0f}",
            "sub": f"1-step incremental: PKR {m1_exp_incr:,.0f} ({active_focus})",
            "accent": "success" if m1_exp_net >= 0 else "danger",
        },
        {
            "label": "6-Month Sim. Net Benefit (Q-Learning)",
            "value": f"PKR {q_row['net_mean']:,.0f}",
            "sub": f"± PKR {q_row['net_sd']:,.0f} SD · Spend PKR {q_row['spend_mean']:,.0f}",
            "accent": "success",
            "pill": (f"ROI {format_roi(q_row['roi_mean'])}", "success"),
        },
        {
            "label": "6-Month Sim. Net Benefit (SMS High-Risk)",
            "value": f"PKR {sms_row['net_mean']:,.0f}",
            "sub": f"± PKR {sms_row['net_sd']:,.0f} SD · ROI {format_roi(sms_row['roi_mean'])}",
            "accent": "warning",
        },
    ]
)

# Animated Month-1 Budget Utilization Meter
with st.container(key="lg_metric_sim_meter"):
    probability_meter(
        f"Month-1 budget utilization ({active_focus})",
        m1_util,
        color=COLORS["success"] if m1_util < 0.85 else COLORS["warning"],
        right_text=f"PKR {m1_spend:,.0f} / PKR {active_budget:,.0f} ({m1_util:.1%})",
    )
    if active_budget >= 300_000 and is_base_costs:
        st.caption(
            "Why PKR 500k and PKR 300k produce identical Q-Learning allocations: ratio-ranked Q-Learning spends ~PKR 50,130 in Month 1 "
            "(~PKR 232k over 6 months), so neither cap is binding. Try the **Tight Cap · 13k** preset to inspect budget-constrained tradeoffs."
        )

st.space("small")

# Row 1: Policy Summary Table + Paired Differences + Box Plot
s1, s2 = st.columns([1.25, 1.0])
with s1:
    with st.container(key="lg_chart_sim_summary"):
        section_header(
            f"6-month paired policy comparison ({active_n_runs} runs)",
            "Distinct financial metrics kept separate; Wait ROI is displayed as N/A when spend = 0.",
        )
        disp_sum = summ.copy()
        disp_sum["Policy"] = disp_sum["policy"].map(
            {"q_learning": "Q-Learning (Budgeted)", "sms_high_risk": "SMS High-Risk", "wait": "Wait Baseline"}
        )
        disp_sum["ROI"] = [format_roi(v) for v in disp_sum["roi_mean"]]
        st.dataframe(
            disp_sum[["Policy", "spend_mean", "incremental_mean", "net_mean", "net_sd", "ROI", "end_high_share"]],
            hide_index=True,
            height=165,
            column_config={
                "spend_mean": st.column_config.NumberColumn("6m Spend (PKR)", format="%,.0f"),
                "incremental_mean": st.column_config.NumberColumn("Incremental (PKR)", format="%,.0f"),
                "net_mean": st.column_config.NumberColumn("6m Net (PKR)", format="%,.0f"),
                "net_sd": st.column_config.NumberColumn("Net SD", format="%,.0f"),
                "ROI": st.column_config.TextColumn("Sim. ROI"),
                "end_high_share": st.column_config.NumberColumn("End High-Risk", format="%.1%"),
            },
            alt="Simulated 6-month spend, incremental contribution, net benefit, and ROI by policy",
        )
        st.markdown("**Paired Differences (Identical Seeds & Starting Risks)**")
        st.dataframe(
            sim["paired_df"],
            hide_index=True,
            height=120,
            column_config={
                "comparison": st.column_config.TextColumn("Comparison"),
                "mean_diff": st.column_config.NumberColumn("Mean Diff (PKR)", format="%+,.0f"),
                "sd": st.column_config.NumberColumn("SD", format="%,.0f"),
                "ci95_low": st.column_config.NumberColumn("95% CI Low", format="%+,.0f"),
                "ci95_high": st.column_config.NumberColumn("95% CI High", format="%+,.0f"),
                "runs_better": st.column_config.TextColumn("Q Wins"),
            },
            alt="Paired net benefit differences and 95 percent confidence intervals across simulation runs",
        )

with s2:
    with st.container(key="lg_chart_sim_box"):
        section_header(
            "Net benefit variability (paired runs)",
            "Distribution of 6-month simulated net benefit across random seeds.",
        )
        runs_df = sim["runs_df"]
        box_groups = {
            "Q-Learning": runs_df[runs_df["policy"] == "q_learning"]["net"].tolist(),
            "SMS High-Risk": runs_df[runs_df["policy"] == "sms_high_risk"]["net"].tolist(),
            "Wait": runs_df[runs_df["policy"] == "wait"]["net"].tolist(),
        }
        render_boxplot(
            box_groups,
            y_name="6m Net Benefit (PKR)",
            height=305,
            key="sim_net_boxplot",
            alt="Box plot of 6-month simulated net benefit across Q-Learning, SMS High-Risk, and Wait",
        )

st.space("small")

# Row 2: Monthly Spending & Action Mix Over 6-Month Horizon
m_left, m_right = st.columns(2)
with m_left:
    with st.container(key="lg_chart_sim_monthly_spend"):
        section_header(
            "Monthly Q-Learning spend over 6-month horizon",
            f"Budget resets every month (cap = PKR {active_budget:,.0f}).",
        )
        mdf = sim["monthly_df"].copy()
        mdf["Month"] = mdf["month"].map(lambda m: f"Month {int(m)}")
        render_bar_chart(
            mdf[["Month", "spend"]].rename(columns={"spend": "Avg Spend (PKR)"}),
            x="Month",
            y="Avg Spend (PKR)",
            y_name="PKR",
            colors=[COLORS["cyan"]],
            height=285,
            key="sim_m_spend_bar",
            alt="Average monthly Q-learning retention spending across months 1 through 6",
        )

with m_right:
    with st.container(key="lg_chart_sim_action_mix"):
        section_header(
            "Monthly action mix (Q-Learning)",
            "Average customer counts receiving each intervention per simulated month.",
        )
        mix_cols = [f"n_{a}" for a in PL.ACTIONS]
        mix_df = sim["monthly_df"][["month"] + mix_cols].copy()
        mix_df["Month"] = mix_df["month"].map(lambda m: f"M{int(m)}")
        rename_map = {f"n_{a}": a.title() for a in PL.ACTIONS}
        mix_df = mix_df.rename(columns=rename_map)
        render_bar_chart(
            mix_df[["Month"] + [a.title() for a in PL.ACTIONS]],
            x="Month",
            y=[a.title() for a in PL.ACTIONS],
            stack="actions",
            y_name="Customers",
            colors=[COLORS["slate"], COLORS["cyan"], COLORS["indigo"], COLORS["success"], COLORS["warning"], COLORS["danger"]],
            height=285,
            key="sim_action_stack",
            alt="Stacked monthly customer counts by assigned retention action over six months",
        )

st.space("small")

# Row 3: Saved Benchmark Scenarios Comparison (PKR 500k vs 300k (-40%) vs Cost Shock vs 13k Tight Cap)
with st.container(key="lg_chart_sim_benchmarks"):
    section_header(
        "Saved benchmark scenarios (Notebook 08 — 20 paired runs each)",
        "Direct comparison of Base (500k), -40% Reduced Budget (300k), Cost Shock (×1.5), and Tight Cap Stress (13k).",
    )
    bm = saved_summary.copy()
    bm["ROI"] = [format_roi(v) for v in bm["ROI_%"]]
    st.dataframe(
        bm[["scenario", "policy", "spend", "incremental", "net_benefit", "net_sd", "ROI"]],
        hide_index=True,
        height=290,
        column_config={
            "scenario": st.column_config.TextColumn("Scenario", pinned=True),
            "policy": st.column_config.TextColumn("Policy"),
            "spend": st.column_config.NumberColumn("6m Spend (PKR)", format="%,.0f"),
            "incremental": st.column_config.NumberColumn("Incremental (PKR)", format="%,.0f"),
            "net_benefit": st.column_config.NumberColumn("6m Net Benefit (PKR)", format="%,.0f"),
            "net_sd": st.column_config.NumberColumn("Net SD", format="%,.0f"),
            "ROI": st.column_config.TextColumn("Sim. ROI"),
        },
        alt="Comparison of saved 20-run benchmark scenarios including 500k base, 300k budget cut, cost shock, and 13k tight cap",
    )

st.space("small")

# Row 4: Customer-Level Month-1 Allocation Table + CSV Export
with st.container(key="lg_chart_sim_alloc_tbl"):
    section_header(
        f"Customer-level Month-1 allocation ({active_focus}, cap PKR {active_budget:,.0f})",
        "Every customer receives at most one affordable action; Waiting is chosen whenever no positive affordable option remains.",
    )
    af1, af2, af3 = st.columns([1.2, 1.2, 1.0], vertical_alignment="bottom")
    with af1:
        act_filt = st.multiselect("Filter by action", options=PL.ACTIONS, default=[], placeholder="All actions", key="sim_act_filt")
    with af2:
        rsk_filt = st.multiselect("Filter by risk", options=["high", "medium", "low"], default=[], placeholder="All risk tiers", key="sim_rsk_filt")
    alloc_view = alloc_m1.copy()
    if act_filt:
        alloc_view = alloc_view[alloc_view["action"].isin(act_filt)]
    if rsk_filt:
        alloc_view = alloc_view[alloc_view["risk"].isin(rsk_filt)]

    with af3:
        st.download_button(
            "Download allocation CSV",
            data=alloc_view.to_csv(index=False).encode("utf-8"),
            file_name=f"intelliretain_allocation_{active_focus}_{int(active_budget)}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    st.dataframe(
        alloc_view[
            [
                "customer_id",
                "segment_label",
                "risk",
                "hmm_state",
                "p_churn",
                "action",
                "cost",
                "exp_incremental_contribution_1step",
                "exp_net_1step",
                "q_advantage",
            ]
        ],
        hide_index=True,
        height=310,
        column_config={
            "customer_id": st.column_config.NumberColumn("Customer ID", format="%d", pinned=True),
            "segment_label": st.column_config.TextColumn("Segment"),
            "risk": st.column_config.TextColumn("Risk"),
            "hmm_state": st.column_config.TextColumn("HMM State"),
            "p_churn": st.column_config.ProgressColumn("p(Churn)", min_value=0.0, max_value=1.0, format="%.3f"),
            "action": st.column_config.TextColumn("Action"),
            "cost": st.column_config.NumberColumn("Cost (PKR)", format="%.0f"),
            "exp_incremental_contribution_1step": st.column_config.NumberColumn("1-Step Incr. (PKR)", format="%.1f"),
            "exp_net_1step": st.column_config.NumberColumn("1-Step Net (PKR)", format="%.1f"),
            "q_advantage": st.column_config.NumberColumn("Q-Advantage (PKR)", format="%.1f"),
        },
        alt="Customer-level Month-1 intervention assignments, costs, and expected simulated benefits",
    )
