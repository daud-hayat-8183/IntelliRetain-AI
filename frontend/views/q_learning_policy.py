"""Page 7 — Q-Learning & Retention Policy."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import ir_policy as PL
from frontend.charts import COLORS, render_heatmap, render_line_chart
from frontend.components import (
    methodology_callout,
    page_header,
    render_kpi_grid,
    section_header,
)
from services.data_service import format_roi, load_table
from services.policy_service import (
    demonstrate_manual_q_update,
    get_q_heatmap_df,
    get_seed_agreement_summary,
    load_q_table_bundle,
)

q_bundle = load_q_table_bundle()
q_curves = load_table("q_learning_curves").rename(columns={"Unnamed: 0": "episode"})
q_pol_tbl = get_seed_agreement_summary()
uncapped_tbl = load_table("q_policy_comparison_uncapped")
ranked_m1 = load_table("budget_ranked_options_month1")

n_exact_match = int((q_pol_tbl["learned"] == q_pol_tbl["exact_optimum"]).sum())
max_regret = float(q_pol_tbl["regret"].max())
alpha0, alpha_n0, alpha_min = q_bundle["alpha_schedule"]
eps_s, eps_e, eps_frac = q_bundle["eps"]

page_header(
    "Q-Learning & Retention Policy",
    "Tabular reinforcement learning agent trained across three random seeds on the 6-month retention Markov Decision Process, compared against exact dynamic programming and budget-constrained ranking.",
    pills=[
        (f"{int(q_bundle['episodes']):,} episodes/seed × {len(q_bundle['seeds'])} seeds", "info"),
        (f"Horizon: {int(q_bundle['horizon'])} months · γ = {q_bundle['gamma']:.2f}", "indigo"),
        (f"Exact Optimum Match: {n_exact_match}/{len(q_pol_tbl)} states", "success"),
    ],
)

render_kpi_grid(
    [
        {
            "label": "Training Episodes & Seeds",
            "value": f"{int(q_bundle['episodes']):,} × {len(q_bundle['seeds'])}",
            "sub": f"Seeds {q_bundle['seeds']} · 6 actions · 18 states",
            "accent": "cyan",
        },
        {
            "label": "Discount & Exploration",
            "value": f"γ = {q_bundle['gamma']:.2f} · ε: {eps_s:.1f}→{eps_e:.2f}",
            "sub": f"Linear ε-decay over {eps_frac:.0%} of episodes",
            "accent": "cyan",
        },
        {
            "label": "Adaptive Learning Rate α(n)",
            "value": f"{alpha0} / (1 + n/{alpha_n0})",
            "sub": f"Floored at α_min = {alpha_min}",
            "accent": "warning",
        },
        {
            "label": "Exact-Optimum Agreement",
            "value": f"{n_exact_match} / {len(q_pol_tbl)} states",
            "sub": f"Max Bellman regret: PKR {max_regret:.1f}",
            "accent": "success",
        },
    ]
)

# Row 1: Training Curves & Interactive Q-Table Heatmap
c1, c2 = st.columns([1.05, 1.25])
with c1:
    with st.container(key="lg_chart_ql_curves"):
        section_header(
            "Q-Learning training convergence (3 seeds)",
            "Paired evaluation mean 6-month return per customer at every 2,500 episodes.",
        )
        curve_df = q_curves.rename(columns={"episode": "Episode", "11": "Seed 11", "22": "Seed 22", "33": "Seed 33"})
        render_line_chart(
            curve_df,
            x="Episode",
            y=["Seed 11", "Seed 22", "Seed 33"],
            x_name="Training Episode",
            y_name="Mean 6m Return (PKR)",
            colors=[COLORS["cyan"], COLORS["indigo"], COLORS["success"]],
            height=330,
            key="ql_curves_line",
            alt="Q-Learning paired evaluation return curves across seeds 11, 22, and 33 up to 100,000 episodes",
        )

with c2:
    with st.container(key="lg_chart_ql_heatmap"):
        section_header(
            "Interactive Q-table heatmap Q(risk, remaining, action)",
            "Inspect learned discounted Q-values (PKR) by remaining months and seed vs. exact DP optimum.",
        )
        qh1, qh2 = st.columns(2)
        with qh1:
            rem_sel = st.slider("Remaining months in horizon", min_value=1, max_value=6, value=6, step=1, key="ql_rem_slider")
        with qh2:
            src_sel = st.selectbox(
                "Q-value source",
                options=["mean", "exact_optimum", "seed_11", "seed_22", "seed_33"],
                format_func=lambda s: {
                    "mean": "3-Seed Mean Q-Table (Deployed)",
                    "exact_optimum": "Exact Dynamic Programming Optimum",
                    "seed_11": "Seed 11 Q-Table",
                    "seed_22": "Seed 22 Q-Table",
                    "seed_33": "Seed 33 Q-Table",
                }[s],
                key="ql_src_select",
            )
        q_df = get_q_heatmap_df(remaining=rem_sel, source=src_sel)
        render_heatmap(
            q_df.values,
            x_labels=[f"{a}\n(PKR {int(c)})" for a, c in zip(PL.ACTIONS, PL.COST)],
            y_labels=list(q_df.index),
            precision=1,
            height=265,
            key="ql_q_heatmap",
            alt=f"Q-value heatmap across three risk states and six actions with {rem_sel} months remaining",
        )

st.space("small")

# Row 2: Unconstrained Greedy Q vs. Budget-Constrained Ratio Ranking
methodology_callout(
    "Why Unconstrained Greedy Q Differs from Budget-Constrained Allocation",
    "In an unconstrained MDP (argmax Q), high-risk customers receive a PKR 500 Voucher (Q-advantage PKR 211.6, total 6m spend PKR 6.96M, ROI 69.0%). "
    "Under a monthly budget cap, `allocate_q()` ranks all positive-advantage (risk, action) pairs by **advantage per PKR spent** (`advantage / unit_cost`). "
    "High-risk Email yields **PKR 10.11 advantage per rupee** vs. PKR 0.42/rupee for Voucher—so budgeted allocation assigns Emails first, achieving ~894% ROI!",
    variant="info",
)

u1, u2 = st.columns([1.15, 1.0])
with u1:
    with st.container(key="lg_chart_ql_ranked"):
        section_header(
            "Month-1 positive-advantage action ranking (ratio vs. raw advantage)",
            "Exact ranking used by `ir_policy.candidate_pairs()` at remaining = 6 months.",
        )
        st.dataframe(
            ranked_m1,
            hide_index=True,
            height=275,
            column_config={
                "rank": st.column_config.NumberColumn("Rank", format="%d"),
                "risk": st.column_config.TextColumn("Risk State"),
                "action": st.column_config.TextColumn("Action"),
                "unit_cost": st.column_config.NumberColumn("Cost (PKR)", format="%.0f"),
                "advantage_PKR": st.column_config.NumberColumn("Q-Advantage (PKR)", format="%.2f"),
                "advantage_per_rupee": st.column_config.NumberColumn("Adv / PKR", format="%.3f"),
            },
            alt="Positive advantage risk-action pairs ranked by Q-advantage per PKR spent",
        )

with u2:
    with st.container(key="lg_chart_ql_uncapped"):
        section_header(
            "Uncapped greedy Q-policy comparison",
            "20 paired runs with NO monthly budget ceiling (tables/q_policy_comparison_uncapped.csv).",
        )
        unc_disp = uncapped_tbl.copy()
        unc_disp["ROI"] = [format_roi(v) for v in unc_disp["roi_mean"]]
        st.dataframe(
            unc_disp[["policy", "spend_mean", "incr_mean", "net_mean", "ROI"]],
            hide_index=True,
            height=170,
            column_config={
                "policy": st.column_config.TextColumn("Policy"),
                "spend_mean": st.column_config.NumberColumn("6m Spend (PKR)", format="%,.0f"),
                "incr_mean": st.column_config.NumberColumn("Incremental (PKR)", format="%,.0f"),
                "net_mean": st.column_config.NumberColumn("6m Net (PKR)", format="%,.0f"),
                "ROI": st.column_config.TextColumn("ROI"),
            },
            alt="Uncapped 6-month policy comparison between greedy Q-learning, SMS high-risk, and wait",
        )
        st.caption(
            "Action catalog (ir_policy.py): Wait (PKR 0, 0%), Email (PKR 10, 4%), SMS (PKR 25, 7%), "
            "Voucher (PKR 500, 27%), Loyalty (PKR 750, 34%), Call (PKR 1,000, 42%)."
        )

st.space("small")

# Row 3: Full 18-State Learned Policy vs. Exact Optimum & Seed Agreement
with st.container(key="lg_chart_ql_policy_tbl"):
    section_header(
        "Learned greedy policy vs. exact optimum across all 18 states",
        "Where learned and exact optimum differ (3 states), Bellman regret is small (PKR 11.2–29.5) because the top two actions have nearly identical value.",
    )
    st.dataframe(
        q_pol_tbl,
        hide_index=True,
        height=310,
        column_config={
            "remaining": st.column_config.NumberColumn("Rem. Mo", format="%d"),
            "risk": st.column_config.TextColumn("Risk"),
            "learned": st.column_config.TextColumn("Learned"),
            "exact_optimum": st.column_config.TextColumn("Exact Opt."),
            "seeds": st.column_config.TextColumn("3-Seed Votes"),
            "regret": st.column_config.NumberColumn("Regret (PKR)", format="%.2f"),
            "Q_wait": st.column_config.NumberColumn("Q(wait)", format="%.1f"),
            "Q_email": st.column_config.NumberColumn("Q(email)", format="%.1f"),
            "Q_sms": st.column_config.NumberColumn("Q(sms)", format="%.1f"),
            "Q_voucher": st.column_config.NumberColumn("Q(voucher)", format="%.1f"),
            "Q_loyalty": st.column_config.NumberColumn("Q(loyalty)", format="%.1f"),
            "Q_call": st.column_config.NumberColumn("Q(call)", format="%.1f"),
        },
        alt="All 18 remaining-month and risk states comparing learned Q-policy, exact DP optimum, and per-seed votes",
    )

st.space("small")

# Row 4: Interactive Manual Bellman Q-Learning Update Demonstration
with st.container(key="lg_ctrl_ql_bellman"):
    section_header(
        "Interactive Bellman Q-learning update demonstration",
        "Reproduces Notebook 07 Cell 14 using `starter.simulate()` and the deployed learning-rate schedule.",
    )
    st.latex(r"Q_{\text{new}}(s, a) = Q_{\text{old}}(s, a) + \alpha(n)\Big[\, r + \gamma \max_{a'} Q(s', a') - Q_{\text{old}}(s, a) \,\Big]")
    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        demo_risk = st.selectbox("Current risk", options=[0, 1, 2], index=2, format_func=lambda r: PL.RISK_NAMES[r].title(), key="ql_demo_risk")
    with b2:
        demo_rem = st.slider("Remaining months", 1, 6, 3, key="ql_demo_rem")
    with b3:
        demo_act = st.selectbox("Action taken", options=list(range(6)), index=3, format_func=lambda a: f"{PL.ACTIONS[a]} (PKR {int(PL.COST[a])})", key="ql_demo_act")
    with b4:
        demo_n = st.number_input("Visit count n", min_value=1, max_value=50000, value=500, step=50, key="ql_demo_n")
    with b5:
        demo_seed = st.number_input("RNG seed", min_value=0, max_value=99999, value=7, step=1, key="ql_demo_seed")

    step = demonstrate_manual_q_update(demo_risk, demo_rem, demo_act, int(demo_n), int(demo_seed))
    s_cols = st.columns(4)
    s_cols[0].metric("Simulated Reward r", f"PKR {step['reward']:,.0f}", "Event saved!" if step["saved_event"] else "No save drawn")
    s_cols[1].metric("Next Risk State s'", step["next_risk_name"].title(), f"max Q' = PKR {step['best_next']:,.1f}")
    s_cols[2].metric("TD Target & α(n)", f"PKR {step['target']:,.1f}", f"α = {step['alpha']:.4f}")
    s_cols[3].metric("Updated Q_new(s, a)", f"PKR {step['q_new']:,.2f}", f"{step['q_new'] - step['q_old']:+.2f} vs Q_old ({step['q_old']:,.2f})")
    if demo_rem == 1:
        st.caption("At the final step (remaining = 1), continuation value is 0, so TD target equals immediate reward r.")
