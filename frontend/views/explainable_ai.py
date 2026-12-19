"""Page 6 — Dynamic Explainable AI (SHAP, LIME, Permutation Importance & PDP/ICE)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.charts import (
    COLORS,
    axis_style,
    base_chart_option,
    render_bar_chart,
)
from frontend.components import (
    methodology_callout,
    page_header,
    render_kpi_grid,
    section_header,
)
from services.data_service import (
    format_month,
    load_snapshot_view,
    load_table,
)
from services.explainability_service import (
    compute_pdp_ice,
    explain_customer,
    feature_label,
)
from services.model_service import (
    CHURN_FAMILIES,
    MODEL_DISPLAY_NAMES,
    load_model_feature_cols,
)

shap_global = load_table("xai_shap_global").rename(columns={"Unnamed: 0": "feature"})
perm_imp = load_table("xai_permutation_importance")
group_perm = load_table("xai_group_permutation")
feats_all = load_model_feature_cols()

page_header(
    "Explainable AI",
    "Dynamic customer-level SHAP and LIME local attributions computed on demand for the selected customer, snapshot, and model, alongside global feature importance and partial dependence.",
    pills=[
        ("SHAP: Permutation (100-row Dev BG)", "info"),
        ("LIME: Tabular (3,000-row Dev BG)", "indigo"),
        ("Non-Causal Model Diagnostics", "warning"),
    ],
)

# Control Bar in Floating Control Glass
with st.container(key="lg_ctrl_xai_controls"):
    xc1, xc2, xc3, xc4 = st.columns([1.0, 1.2, 1.3, 1.0], vertical_alignment="bottom")
    with xc1:
        xai_snap = st.selectbox(
            "Test snapshot",
            options=[22, 21],
            index=0 if st.session_state.get("selected_snapshot", 22) == 22 else 1,
            format_func=lambda s: f"Snapshot {s} ({format_month(s)})",
            key="xai_snap_select",
        )
    snap_df = load_snapshot_view(xai_snap)
    avail_cids = snap_df["customer_id"].tolist()
    default_cid = st.session_state.get("selected_customer_id", 15098)
    if default_cid not in avail_cids:
        default_cid = avail_cids[0]

    with xc2:
        xai_cid = st.selectbox(
            "Customer ID to explain",
            options=avail_cids,
            index=avail_cids.index(default_cid),
            format_func=lambda cid: f"Customer {cid}",
            key="xai_customer_select",
        )
        st.session_state.selected_customer_id = int(xai_cid)
    with xc3:
        xai_model = st.selectbox(
            "Churn model family",
            options=CHURN_FAMILIES,
            index=0,
            format_func=lambda f: MODEL_DISPLAY_NAMES.get(f, f),
            key="xai_model_select",
        )
    with xc4:
        run_explain = st.button(
            "Explain customer",
            type="primary",
            icon=":material/psychology:",
            width="stretch",
        )

# Automatically compute for the active customer (cached!) or when button clicked
# Using a status indicator so students clearly see dynamic computation vs cached retrieval
xai_cache_key = f"{int(xai_cid)}_{int(xai_snap)}_{xai_model}"
if "xai_computed_keys" not in st.session_state:
    st.session_state.xai_computed_keys = set()

should_compute = run_explain or (xai_cache_key in st.session_state.xai_computed_keys) or (len(st.session_state.xai_computed_keys) == 0)

if should_compute:
    try:
        with st.spinner(f"Computing dynamic SHAP & LIME explanations for Customer {int(xai_cid)} ({MODEL_DISPLAY_NAMES[xai_model]})…"):
            exp = explain_customer(
                customer_id=int(xai_cid),
                snapshot=int(xai_snap),
                model_family=xai_model,
            )
        st.session_state.xai_computed_keys.add(xai_cache_key)
    except Exception as exc:
        st.error(f"Could not generate explanation for Customer {int(xai_cid)}: {exc}", title="Explanation error")
        exp = None
else:
    st.info(
        f"Click **Explain customer** to compute fresh local SHAP and LIME explanations for Customer {int(xai_cid)} "
        f"using {MODEL_DISPLAY_NAMES[xai_model]} (results are cached per customer/model pair)."
    )
    exp = None

if exp is not None:
    render_kpi_grid(
        [
            {
                "label": f"Customer {exp['customer_id']} Predicted p(Churn)",
                "value": f"{exp['p_churn']:.1%}",
                "sub": f"{exp['segment_label']} · HMM: {exp['hmm_state']}",
                "accent": "danger" if exp["p_churn"] >= 0.6 else ("warning" if exp["p_churn"] >= 0.3 else "success"),
            },
            {
                "label": "SHAP Background Base Value",
                "value": f"{exp['base_value']:.1%}",
                "sub": f"Additivity check error: {exp['additivity_error']:.4f}",
                "accent": "cyan",
            },
            {
                "label": "LIME Local Surrogate Pred / R²",
                "value": f"{exp['lime_local_pred']:.1%} / {exp['lime_r2']:.3f}",
                "sub": "Local linear ridge fidelity around this customer",
                "accent": "warning",
            },
            {
                "label": "SHAP vs. LIME Rank Agreement",
                "value": f"ρ = {exp['spearman_rho']:.2f}",
                "sub": f"Top-5 overlap: {exp['top5_overlap']}/5 · Top-8 sign match: {exp['top8_same_sign']}/8",
                "accent": "success" if exp["top5_overlap"] >= 3 else "warning",
            },
        ]
    )

    methodology_callout("Plain-English Local Attribution Summary", exp["narrative"], variant="info")

    comp = exp["comparison"]

    # Local SHAP and Local LIME Side-by-Side
    l_col, r_col = st.columns(2)
    with l_col:
        with st.container(key="lg_chart_xai_shap_local"):
            section_header(
                f"Local SHAP contributions — Customer {exp['customer_id']}",
                "Exact additive shifts on p(churn) from the 100-row dev background. Red pushes churn up; cyan reduces risk.",
            )
            top_shap = comp.reindex(comp["abs_shap"].sort_values(ascending=False).index).head(12).iloc[::-1]
            shap_plot = pd.DataFrame(
                {
                    "Feature": [f"{r.label} ({r.value:.3g})" for r in top_shap.itertuples()],
                    "SHAP Effect": top_shap["shap"].round(4).values,
                }
            )
            shap_colors = [COLORS["danger"] if v > 0 else COLORS["cyan"] for v in shap_plot["SHAP Effect"]]
            render_bar_chart(
                shap_plot,
                x="Feature",
                y="SHAP Effect",
                horizontal=True,
                y_name="Shift in p(churn)",
                per_bar_colors=shap_colors,
                height=385,
                key="xai_shap_local_bar",
                alt=f"Top twelve local SHAP feature contributions for customer {exp['customer_id']}",
            )

    with r_col:
        with st.container(key="lg_chart_xai_lime_local"):
            section_header(
                f"Local LIME weights — Customer {exp['customer_id']}",
                "Discretized local linear surrogate weights. Note: LIME weights are NOT on the identical additive scale as SHAP.",
            )
            top_lime = comp.reindex(comp["abs_lime"].sort_values(ascending=False).index).head(12).iloc[::-1]
            lime_plot = pd.DataFrame(
                {
                    "Rule": top_lime["lime_rule"].values,
                    "LIME Weight": top_lime["lime"].round(4).values,
                }
            )
            lime_colors = [COLORS["danger"] if v > 0 else COLORS["cyan"] for v in lime_plot["LIME Weight"]]
            render_bar_chart(
                lime_plot,
                x="Rule",
                y="LIME Weight",
                horizontal=True,
                y_name="Local Surrogate Weight",
                per_bar_colors=lime_colors,
                height=385,
                key="xai_lime_local_bar",
                alt=f"Top twelve local LIME rule weights for customer {exp['customer_id']}",
            )

    with st.container(key="lg_chart_xai_compare_tbl"):
        section_header(
            "SHAP vs. LIME aligned comparison",
            "Compare feature ranks and directional sign agreement (raw magnitudes use different local approximations).",
        )
        st.dataframe(
            comp[["label", "value", "shap", "shap_rank", "lime", "lime_rank", "same_sign", "lime_rule"]],
            hide_index=True,
            height=300,
            column_config={
                "label": st.column_config.TextColumn("Feature", pinned=True),
                "value": st.column_config.NumberColumn("Customer Value", format="%.3f"),
                "shap": st.column_config.NumberColumn("SHAP Effect", format="%+.4f"),
                "shap_rank": st.column_config.NumberColumn("SHAP Rank", format="%d"),
                "lime": st.column_config.NumberColumn("LIME Weight", format="%+.4f"),
                "lime_rank": st.column_config.NumberColumn("LIME Rank", format="%d"),
                "same_sign": st.column_config.CheckboxColumn("Same Sign"),
                "lime_rule": st.column_config.TextColumn("LIME Condition"),
            },
            alt="Side-by-side SHAP and LIME attributions, ranks, and sign agreement for the selected customer",
        )

st.space("small")

# Global Explainability: Global SHAP, Permutation Importance, Group Permutation, and Interactive PDP/ICE
g1, g2 = st.columns(2)
with g1:
    with st.container(key="lg_chart_xai_global_shap"):
        section_header(
            "Global SHAP feature importance",
            "Mean |SHAP| over a seeded Month-22 sample (tables/xai_shap_global.csv).",
        )
        sg = shap_global.sort_values("mean_abs_shap", ascending=False).head(12).iloc[::-1].copy()
        sg["Label"] = sg["feature"].map(feature_label)
        render_bar_chart(
            sg[["Label", "mean_abs_shap"]].rename(columns={"mean_abs_shap": "Mean |SHAP|"}),
            x="Label",
            y="Mean |SHAP|",
            horizontal=True,
            y_name="Mean |SHAP| on p(churn)",
            colors=[COLORS["cyan"]],
            height=355,
            key="xai_global_shap_bar",
            alt="Top twelve features ranked by global mean absolute SHAP impact",
        )

with g2:
    with st.container(key="lg_chart_xai_perm"):
        section_header(
            "Permutation & group permutation importance",
            "Drop in ROC-AUC when shuffling a single feature vs. shuffling an entire correlated feature family.",
        )
        perm_view = st.segmented_control(
            "Importance view",
            options=["By Feature Group", "Individual Features"],
            default="By Feature Group",
            label_visibility="collapsed",
            key="xai_perm_mode",
        )
        if perm_view == "By Feature Group":
            gp = group_perm.sort_values("auc_drop", ascending=True).copy()
            gp["Group"] = gp["group"].str.title()
            render_bar_chart(
                gp[["Group", "auc_drop"]].rename(columns={"auc_drop": "AUC Drop"}),
                x="Group",
                y="AUC Drop",
                horizontal=True,
                y_name="Mean ROC-AUC Drop",
                colors=[COLORS["indigo"]],
                height=315,
                key="xai_group_perm_bar",
                alt="ROC-AUC drop when permuting correlated feature groups, highest for frequency and monetary",
            )
        else:
            pi = perm_imp.sort_values("auc_drop", ascending=False).head(12).iloc[::-1].copy()
            pi["Label"] = pi["feature"].map(feature_label)
            render_bar_chart(
                pi[["Label", "auc_drop"]].rename(columns={"auc_drop": "AUC Drop"}),
                x="Label",
                y="AUC Drop",
                horizontal=True,
                y_name="Mean ROC-AUC Drop",
                colors=[COLORS["indigo"]],
                height=315,
                key="xai_ind_perm_bar",
                alt="Top twelve individual features by permutation ROC-AUC drop",
            )

st.space("small")

# Interactive Partial Dependence + IQR Band (with Selected Customer Marker)
with st.container(key="lg_chart_xai_pdp"):
    section_header(
        "Interactive Partial Dependence (PDP) & ICE spread",
        "Shows average model response across a feature's 5th–95th percentile range. Caveat: PDP assumes feature independence even where inputs correlate.",
    )
    pdp_feat = st.selectbox(
        "Select feature for Partial Dependence",
        options=["active_months_6", "hmm_loglik_pm", "monetary_6m", "freq_6m", "recency", "hmm_engaged", "return_rate"],
        format_func=feature_label,
        key="xai_pdp_feature",
    )
    pdp_res = compute_pdp_ice(pdp_feat, model_family=xai_model)
    pdp_df = pdp_res["pdp_df"]
    cust_feat_val = float(snap_df[snap_df["customer_id"] == int(xai_cid)].iloc[0][pdp_feat])

    opt_pdp = base_chart_option(legend=True, tooltip_trigger="axis")
    opt_pdp["xAxis"] = axis_style(pdp_res["label"], "value")
    opt_pdp["yAxis"] = axis_style("Predicted p(Churn)", "value", min=0, max=1)
    pdp_series = [
        {
            "type": "line",
            "name": "Partial Dependence (Mean)",
            "smooth": False,
            "lineStyle": {"width": 3.0, "color": COLORS["danger"]},
            "itemStyle": {"color": COLORS["danger"]},
            "data": pdp_df[["grid", "avg_p_churn"]].values.tolist(),
            "markLine": {
                "symbol": ["none", "none"],
                "lineStyle": {"type": "dashed", "color": COLORS["cyan"], "width": 2},
                "label": {"formatter": f"Cust {int(xai_cid)}: {cust_feat_val:.2f}", "color": COLORS["cyan"]},
                "data": [{"xAxis": round(cust_feat_val, 4)}],
            },
        },
        {
            "type": "line",
            "name": "75th Percentile (ICE)",
            "smooth": False,
            "showSymbol": False,
            "lineStyle": {"width": 1.4, "type": "dashed", "color": COLORS["slate"]},
            "data": pdp_df[["grid", "p75"]].values.tolist(),
        },
        {
            "type": "line",
            "name": "25th Percentile (ICE)",
            "smooth": False,
            "showSymbol": False,
            "lineStyle": {"width": 1.4, "type": "dashed", "color": COLORS["slate"]},
            "data": pdp_df[["grid", "p25"]].values.tolist(),
        },
    ]
    opt_pdp["series"] = pdp_series
    st.echarts_chart(
        opt_pdp,
        height=310,
        key="xai_pdp_chart",
        alt=f"Partial dependence curve and interquartile ICE spread for {pdp_res['label']} with customer {int(xai_cid)} marked",
    )
