"""Page 4 — Customer Segmentation (PCA + K-Means) & Hidden Markov Model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import ir_utils as U
from frontend.charts import (
    COLORS,
    SERIES_PALETTE,
    base_chart_option,
    axis_style,
    render_bar_chart,
    render_heatmap,
    render_line_chart,
)
from frontend.components import (
    methodology_callout,
    page_header,
    render_kpi_grid,
    section_header,
)
from services.data_service import (
    SEGMENT_DESCRIPTIONS,
    SEGMENT_LABELS,
    get_customer_timeline,
    load_snapshot_view,
    load_table,
)
from services.model_service import get_pca_analysis_data

pca_data = get_pca_analysis_data(max_points=2400)
sil_df = load_table("kmeans_silhouette")
seg_profiles = load_table("segment_profiles")
hmm_gv_tbl = load_table("hmm_greedy_vs_viterbi")
snap22 = load_snapshot_view(22)

best_k_row = sil_df.loc[sil_df["silhouette"].idxmax()]

page_header(
    "Customer Segmentation & HMM",
    "Dimensionality reduction via PCA, K-Means clustering (K = 2..6 silhouette selection), business segment profiles, and online forward-filtered Hidden Markov Model engagement inference.",
    pills=[
        (f"PCA: {pca_data['n_components']} PCs ({pca_data['retained_variance']:.1%} var)", "info"),
        (f"Selected K-Means: K = {int(best_k_row['k'])} (Sil {best_k_row['silhouette']:.4f})", "indigo"),
        ("HMM: 3 Hidden States · Forward Filtered", "success"),
    ],
)

render_kpi_grid(
    [
        {
            "label": "Retained Principal Components",
            "value": f"{pca_data['n_components']} / {len(pca_data['features'])}",
            "sub": f"{pca_data['retained_variance']:.2%} variance retained (≥90% target)",
            "accent": "cyan",
        },
        {
            "label": "Optimal K-Means Clusters",
            "value": f"K = {int(best_k_row['k'])}",
            "sub": f"Highest silhouette score: {best_k_row['silhouette']:.4f}",
            "accent": "success",
        },
        {
            "label": "Highest Value-at-Risk Segment",
            "value": "High-Value Regular",
            "sub": "GBP 11.93M dev value-at-risk (Segment 2)",
            "accent": "warning",
        },
        {
            "label": "HMM Hidden States",
            "value": "3 States",
            "sub": "Engaged · Neutral · At-Risk (L/M/H emissions)",
            "accent": "cyan",
        },
    ]
)

# Section 1: PCA Explained Variance + Interactive PCA Scatter
p1, p2 = st.columns([1.0, 1.35])
with p1:
    with st.container(key="lg_chart_seg_pca_var"):
        section_header(
            "PCA explained variance ratio",
            "Signed-log1p → StandardScaler → PCA (svd_solver='full', 90% threshold).",
        )
        vdf = pca_data["variance_df"].copy()
        vdf["Individual %"] = (vdf["explained_variance"] * 100.0).round(2)
        vdf["Cumulative %"] = (vdf["cumulative_variance"] * 100.0).round(2)
        opt_var = base_chart_option(legend=True, tooltip_trigger="axis")
        opt_var["dataset"] = {"source": vdf}
        opt_var["xAxis"] = axis_style("Component", "category", splitLine={"show": False})
        opt_var["yAxis"] = axis_style("Variance (%)", "value", min=0, max=100)
        opt_var["series"] = [
            {
                "type": "bar",
                "name": "Individual %",
                "encode": {"x": "component", "y": "Individual %"},
                "barMaxWidth": 34,
                "itemStyle": {"color": COLORS["cyan"]},
            },
            {
                "type": "line",
                "name": "Cumulative %",
                "smooth": True,
                "encode": {"x": "component", "y": "Cumulative %"},
                "lineStyle": {"width": 2.6, "color": COLORS["indigo"]},
                "itemStyle": {"color": COLORS["indigo"]},
                "markLine": {
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": COLORS["success"]},
                    "label": {"formatter": "90% target", "color": COLORS["success"]},
                    "data": [{"yAxis": 90}],
                },
            },
        ]
        st.echarts_chart(
            opt_var,
            height=320,
            key="pca_var_chart",
            alt="Individual and cumulative variance explained across the six retained principal components reaching 91.6 percent",
        )

with p2:
    with st.container(key="lg_chart_seg_pca_scatter"):
        section_header(
            "PCA customer scatter (PC1 vs. PC2)",
            "2,400 sampled Snapshot 22 customers projected via saved `segmentation.joblib`.",
        )
        sc_df = pca_data["scatter_df"]
        opt_sc = base_chart_option(legend=True, tooltip_trigger="item")
        opt_sc["tooltip"]["formatter"] = "{a}<br/>PC1: {@[0]} · PC2: {@[1]}"
        opt_sc["xAxis"] = axis_style("PC1", "value")
        opt_sc["yAxis"] = axis_style("PC2", "value")
        opt_sc["dataZoom"] = [{"type": "inside"}]
        series_sc = []
        for idx, (seg_id, label) in enumerate(SEGMENT_LABELS.items()):
            sub = sc_df[sc_df["segment"] == seg_id]
            pts = sub[["pc1", "pc2"]].values.tolist()
            series_sc.append(
                {
                    "type": "scatter",
                    "name": label,
                    "symbolSize": 5.5,
                    "itemStyle": {"color": SERIES_PALETTE[idx % len(SERIES_PALETTE)], "opacity": 0.72},
                    "data": pts,
                }
            )
        opt_sc["series"] = series_sc
        st.echarts_chart(
            opt_sc,
            height=320,
            key="pca_scatter_chart",
            alt="PCA scatter plot of Snapshot 22 customers separated into five business segments",
        )

st.space("small")

# Section 2: K-Means Silhouette Comparison & Business Segment Profiles
k1, k2 = st.columns([1.0, 1.4])
with k1:
    with st.container(key="lg_chart_seg_sil"):
        section_header(
            "K-Means silhouette comparison (K = 2..6)",
            "K = 5 achieves the highest silhouette score (0.3435) and cleanest behavioral separation.",
        )
        sil_plot = sil_df.copy()
        sil_plot["K"] = sil_plot["k"].map(lambda k: f"K = {int(k)}" + (" ★" if int(k) == 5 else ""))
        sil_colors = [COLORS["success"] if int(k) == 5 else COLORS["info"] for k in sil_plot["k"]]
        render_bar_chart(
            sil_plot[["K", "silhouette"]],
            x="K",
            y="silhouette",
            y_name="Silhouette Score",
            per_bar_colors=sil_colors,
            height=290,
            key="kmeans_sil_bar",
            alt="Silhouette scores for K equals 2 through 6 peaking at K equals 5",
        )

with k2:
    with st.container(key="lg_chart_seg_profiles"):
        section_header(
            "Business segment profiles (verified against dev profiles)",
            "Underlying K-Means cluster assignments (0–4) are preserved verbatim; business names reflect actual metrics.",
        )
        prof_disp = seg_profiles.copy()
        prof_disp["Segment"] = prof_disp["segment"].map(SEGMENT_LABELS)
        prof_disp["Share %"] = prof_disp["share"] * 100.0
        prof_disp["Churn %"] = prof_disp["churn_rate"] * 100.0
        prof_disp["Purchase %"] = prof_disp["purchase_rate"] * 100.0
        st.dataframe(
            prof_disp[
                ["segment", "Segment", "size", "Share %", "recency", "freq_6m", "monetary_6m", "returns_6m", "Churn %", "Purchase %", "value_at_risk"]
            ],
            hide_index=True,
            height=255,
            column_config={
                "segment": st.column_config.NumberColumn("ID", format="%d"),
                "Segment": st.column_config.TextColumn("Business Label", pinned=True),
                "size": st.column_config.NumberColumn("Dev Rows", format="%d"),
                "Share %": st.column_config.NumberColumn("Share", format="%.1f%%"),
                "recency": st.column_config.NumberColumn("Recency", format="%.2f"),
                "freq_6m": st.column_config.NumberColumn("Orders 6m", format="%.2f"),
                "monetary_6m": st.column_config.NumberColumn("Spend 6m (GBP)", format="%,.1f"),
                "returns_6m": st.column_config.NumberColumn("Returns 6m", format="%.2f"),
                "Churn %": st.column_config.NumberColumn("Churn", format="%.1f%%"),
                "Purchase %": st.column_config.NumberColumn("Purchase", format="%.1f%%"),
                "value_at_risk": st.column_config.NumberColumn("Value at Risk (GBP)", format="%,.0f"),
            },
            alt="Summary behavioral and financial profiles for each of the five customer segments",
        )
        with st.expander("Segment business interpretations", on_change="rerun"):
            for sid, desc in SEGMENT_DESCRIPTIONS.items():
                st.markdown(f"- **Segment {sid} — {SEGMENT_LABELS[sid]}:** {desc}")

st.space("small")

# Section 3: Hidden Markov Model (Matrices + Interactive Customer Inference)
methodology_callout(
    "Why Forward Filtering (Online) Instead of Viterbi Smoothing — And HMM vs. Churn Risk",
    "Viterbi uses the entire sequence (including future months) to decode the most likely state path, which would "
    "introduce look-ahead leakage if fed into a predictive model at snapshot t. IntelliRetain therefore computes "
    "scaled forward-filtered posteriors P(state_t | obs_1..t) strictly from past observations. Also note: HMM "
    "engagement states (engaged / neutral / at_risk) infer latent activity regimes from invoice counts, whereas "
    "risk tiers (low / medium / high) bin the ML churn probability (0.30 / 0.60) for the Q-learning policy.",
    variant="info",
)

h1, h2 = st.columns(2)
with h1:
    with st.container(key="lg_chart_hmm_a"):
        section_header(
            "HMM transition matrix A",
            f"Initial prior PI = [Engaged: {U.PI[0]:.2f}, Neutral: {U.PI[1]:.2f}, At-Risk: {U.PI[2]:.2f}].",
        )
        render_heatmap(
            U.A,
            x_labels=["To Engaged", "To Neutral", "To At-Risk"],
            y_labels=["From Engaged", "From Neutral", "From At-Risk"],
            vmin=0.0,
            vmax=0.85,
            precision=2,
            height=275,
            key="hmm_a_heatmap",
            alt="Three by three HMM state transition probability matrix showing strong state persistence",
        )

with h2:
    with st.container(key="lg_chart_hmm_b"):
        section_header(
            "HMM emission matrix B",
            "Observed monthly invoice count signals: L (0 orders), M (1–2 orders), H (≥3 orders).",
        )
        render_heatmap(
            U.B,
            x_labels=["L (0 orders)", "M (1–2 orders)", "H (≥3 orders)"],
            y_labels=["Engaged", "Neutral", "At-Risk"],
            vmin=0.0,
            vmax=0.85,
            color_stops=["#0B1B30", "#2A245E", "#6458BE", "#9286ED"],
            precision=2,
            height=275,
            key="hmm_b_heatmap",
            alt="Three by three HMM emission probability matrix mapping latent states to L, M, and H activity signals",
        )

st.space("small")

# Interactive Customer HMM Inspection + Greedy vs Viterbi Comparison
with st.container(key="lg_chart_hmm_customer"):
    section_header(
        "Customer HMM filtered probabilities & Greedy vs. Viterbi comparison",
        "Inspect live forward-filtered posteriors, cumulative log-likelihood, and online vs. offline state decoding.",
    )
    sample_cids = snap22["customer_id"].tolist()
    default_cid = st.session_state.get("selected_customer_id", 15098)
    if default_cid not in sample_cids:
        default_cid = sample_cids[0]
    hmm_cid = st.selectbox(
        "Inspect customer HMM sequence",
        options=sample_cids,
        index=sample_cids.index(default_cid),
        format_func=lambda cid: f"Customer {cid}",
        key="hmm_page_customer_select",
    )
    st.session_state.selected_customer_id = int(hmm_cid)
    tl = get_customer_timeline(hmm_cid)
    beh = tl["behavior"]
    active_beh = beh[beh["inferred_state"] != "not_yet_active"]

    m_a, m_b, m_c = st.columns(3)
    m_a.metric("Final Cum. Log-Likelihood", f"{float(beh['cum_loglik'].iloc[-1]):.2f}")
    m_b.metric("Viterbi Path Log-Likelihood", f"{tl['viterbi_loglik']:.2f}")
    m_c.metric("Greedy vs. Viterbi Agreement", f"{tl['agree_rate']:.1%}")

    c_tr, c_gv = st.columns([1.35, 1.0])
    with c_tr:
        hmm_chart_df = active_beh[["month_label", "p_engaged", "p_neutral", "p_at_risk"]].rename(
            columns={
                "month_label": "Month",
                "p_engaged": "P(Engaged)",
                "p_neutral": "P(Neutral)",
                "p_at_risk": "P(At-Risk)",
            }
        )
        render_line_chart(
            hmm_chart_df,
            x="Month",
            y=["P(Engaged)", "P(Neutral)", "P(At-Risk)"],
            y_name="Posterior",
            y_min=0.0,
            y_max=1.0,
            colors=[COLORS["success"], COLORS["info"], COLORS["danger"]],
            height=265,
            key="hmm_cust_post_line",
            alt=f"Filtered HMM state probabilities over active months for customer {int(hmm_cid)}",
        )
    with c_gv:
        st.caption(f"Customer {int(hmm_cid)} signal sequence & decoding comparison:")
        st.dataframe(
            active_beh[["month_label", "visits", "signal_code", "greedy_state", "viterbi_state"]].rename(
                columns={
                    "month_label": "Month",
                    "visits": "Orders",
                    "signal_code": "Signal",
                    "greedy_state": "Greedy (Online)",
                    "viterbi_state": "Viterbi (Full Seq)",
                }
            ),
            hide_index=True,
            height=230,
            alt="Month-by-month comparison of online greedy decoding versus offline Viterbi decoding",
        )

    with st.expander("Notebook 04 textbook divergence example (Greedy vs. Viterbi)", on_change="rerun"):
        st.dataframe(
            hmm_gv_tbl,
            hide_index=True,
            alt="Reference sequence demonstrating where online greedy decoding diverges from full-sequence Viterbi",
        )
