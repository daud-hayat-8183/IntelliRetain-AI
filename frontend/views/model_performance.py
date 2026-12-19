"""Page 5 — Machine Learning Model Performance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from frontend.charts import (
    COLORS,
    SERIES_PALETTE,
    axis_style,
    base_chart_option,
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
from services.data_service import load_table, map_segment_label
from services.model_service import (
    CHURN_FAMILIES,
    MODEL_DISPLAY_NAMES,
    compute_cost_vs_threshold,
    compute_roc_pr_curves,
    evaluate_threshold,
    get_all_churn_test_predictions,
    get_churn_test_results_enriched,
    load_decision_config,
)

cfg = load_decision_config()
test_tbl = get_churn_test_results_enriched()
outer_churn = load_table("churn_model_comparison_outer")
outer_purch = load_table("purchase_model_comparison_outer")
purch_test = load_table("purchase_test_results")
seg_test = load_table("churn_test_by_segment")
svm_cal = load_table("svm_calibration_comparison")

frozen_thr = float(cfg["churn_threshold"])
breakeven_thr = float(cfg["breakeven_threshold"])
c_fp = int(cfg["cost_fp"])
c_fn = int(cfg["cost_fn"])

sel_frozen_row = test_tbl[(test_tbl["family"] == cfg["churn_model"]) & (test_tbl["threshold_rule"] == "cost-optimal (frozen)")].iloc[0]
purch_row = purch_test.iloc[0]

page_header(
    "Machine Learning Model Performance",
    "Locked test-set evaluation (Snapshots 21–22, 10,683 records) across all four churn classifiers and the separate next-month purchase model, with interactive cost-threshold diagnostics.",
    pills=[
        (f"Selected Churn: Decision Tree (thr={frozen_thr:.2f})", "success"),
        ("Selected Purchase: Random Forest", "info"),
        (f"Asymmetric Cost: {c_fp}·FP + {c_fn}·FN", "warning"),
    ],
)

render_kpi_grid(
    [
        {
            "label": "Selected Churn ROC-AUC / PR-AUC",
            "value": f"{sel_frozen_row['auc']:.3f} / {sel_frozen_row['pr_auc']:.3f}",
            "sub": "Decision Tree (max_depth=5, min_leaf=50)",
            "accent": "cyan",
        },
        {
            "label": "Frozen Thr (0.10) Precision / Recall / F1",
            "value": f"{sel_frozen_row['precision']:.3f} / {sel_frozen_row['recall']:.3f} / {sel_frozen_row['f1']:.3f}",
            "sub": f"F1 computed from real precision & recall",
            "accent": "success",
        },
        {
            "label": "Frozen Test Classification Cost",
            "value": f"{int(sel_frozen_row['cost']):,}",
            "sub": f"2×{int(sel_frozen_row['fp']):,} FP + 9×{int(sel_frozen_row['fn']):,} FN (vs 7,546 at 0.50)",
            "accent": "warning",
        },
        {
            "label": "Purchase Model (RF) ROC-AUC / ECE",
            "value": f"{purch_row['auc']:.3f} / {purch_row['ece']:.3f}",
            "sub": f"PR-AUC {purch_row['pr_auc']:.3f} · Brier {purch_row['brier']:.4f}",
            "accent": "cyan",
        },
    ]
)

methodology_callout(
    "Frozen Configuration vs. Exploratory Threshold Analysis",
    f"The churn threshold ({frozen_thr:.2f}) was frozen on development out-of-fold data before touching the locked test set "
    "(decision_config.json: frozen_before_test = true). Moving the exploratory threshold slider below inspects test-set trade-offs "
    "without retuning or modifying the saved model. Do not confuse this classification threshold (0.10) with the separate Q-learning "
    "risk-state boundaries (0.30 and 0.60).",
    variant="info",
)

# Interactive Threshold & Confusion Matrix Lab (Floating Control Glass)
with st.container(key="lg_ctrl_threshold_lab"):
    section_header(
        "Interactive exploratory threshold & confusion matrix",
        "Dynamically recalculates TP, FP, FN, TN, Precision, Recall, F1, and Total Cost = 2·FP + 9·FN on the 10,683 locked test rows.",
    )
    tc1, tc2, tc3 = st.columns([1.0, 1.8, 0.95])
    with tc1:
        chosen_fam = st.selectbox(
            "Model family to inspect",
            options=CHURN_FAMILIES,
            index=0,
            format_func=lambda f: MODEL_DISPLAY_NAMES.get(f, f),
            key="mp_model_select",
        )
    with tc2:
        preset = st.segmented_control(
            "Threshold preset",
            options=["Frozen 0.10", "Break-Even", "Default 0.50", "Custom"],
            default="Frozen 0.10",
            key="mp_thr_preset",
        )
    with tc3:
        if preset == "Frozen 0.10":
            default_thr = float(cfg["family_thresholds"].get(chosen_fam, frozen_thr))
        elif preset == "Break-Even":
            default_thr = round(breakeven_thr, 3)
        elif preset == "Default 0.50":
            default_thr = 0.50
        else:
            default_thr = st.session_state.get("mp_custom_thr", 0.25)

        active_thr = st.slider(
            "Classification threshold",
            min_value=0.01,
            max_value=0.99,
            value=float(default_thr),
            step=0.01,
            key="mp_thr_slider",
        )
        st.session_state.mp_custom_thr = active_thr

with st.spinner("Scoring locked test set across all four churn models…"):
    all_preds = get_all_churn_test_predictions()
    curves = compute_roc_pr_curves()

y_test = all_preds["y_churn"].values
p_test = all_preds[f"p_{chosen_fam}"].values
eval_cur = evaluate_threshold(y_test, p_test, active_thr, c_fp=c_fp, c_fn=c_fn)
eval_050 = evaluate_threshold(y_test, p_test, 0.50, c_fp=c_fp, c_fn=c_fn)
eval_frz = evaluate_threshold(y_test, p_test, float(cfg["family_thresholds"].get(chosen_fam, frozen_thr)), c_fp=c_fp, c_fn=c_fn)

# Confusion Matrix + Cost-vs-Threshold Curve
m1, m2 = st.columns([1.0, 1.35])
with m1:
    with st.container(key="lg_chart_mp_cm"):
        section_header(
            f"Confusion matrix — {MODEL_DISPLAY_NAMES[chosen_fam]} @ {active_thr:.2f}",
            f"Total Cost = 2×{eval_cur['fp']:,} + 9×{eval_cur['fn']:,} = {eval_cur['cost']:,} ({eval_cur['cost_per_1000']:.1f} / 1k customers).",
        )
        cm_mat = np.array([[eval_cur["tn"], eval_cur["fp"]], [eval_cur["fn"], eval_cur["tp"]]], dtype=float)
        render_heatmap(
            cm_mat,
            x_labels=["Pred: Stay (0)", "Pred: Churn (1)"],
            y_labels=["Actual: Stay (0)", "Actual: Churn (1)"],
            color_stops=["#0D1D36", "#1D4D7A", "#2E86DE", "#72DDF7"],
            precision=0,
            height=245,
            key="mp_cm_heatmap",
            alt=f"Confusion matrix at threshold {active_thr:.2f} with {eval_cur['tp']} true positives and {eval_cur['fn']} false negatives",
        )
        cmp_thr = pd.DataFrame(
            {
                "Rule": ["Active Slider", f"Frozen ({eval_frz['threshold']:.2f})", "Default (0.50)"],
                "Precision": [eval_cur["precision"], eval_frz["precision"], eval_050["precision"]],
                "Recall": [eval_cur["recall"], eval_frz["recall"], eval_050["recall"]],
                "F1": [eval_cur["f1"], eval_frz["f1"], eval_050["f1"]],
                "Cost": [eval_cur["cost"], eval_frz["cost"], eval_050["cost"]],
            }
        )
        st.dataframe(
            cmp_thr,
            hide_index=True,
            height=145,
            column_config={
                "Precision": st.column_config.NumberColumn(format="%.4f"),
                "Recall": st.column_config.NumberColumn(format="%.4f"),
                "F1": st.column_config.NumberColumn(format="%.4f"),
                "Cost": st.column_config.NumberColumn("Total Cost", format="%d"),
            },
            alt="Threshold comparison of precision, recall, F1, and total cost",
        )

with m2:
    with st.container(key="lg_chart_mp_cost_curve"):
        section_header(
            f"Classification cost vs. threshold — {MODEL_DISPLAY_NAMES[chosen_fam]}",
            "Missing a churner (FN = 9) costs 4.5× a false alarm (FP = 2), pushing optimal thresholds well below 0.50.",
        )
        cost_curve = compute_cost_vs_threshold(chosen_fam, c_fp=c_fp, c_fn=c_fn)
        render_line_chart(
            cost_curve[["threshold", "total_cost"]].rename(columns={"threshold": "Threshold", "total_cost": "Total Cost"}),
            x="Threshold",
            y="Total Cost",
            x_name="Classification Threshold",
            y_name="Total Cost (2·FP + 9·FN)",
            colors=[COLORS["warning"]],
            area=True,
            height=395,
            key="mp_cost_curve_line",
            mark_x=round(active_thr, 2),
            mark_label=f"thr={active_thr:.2f}",
            alt="Classification cost across decision thresholds from 0.01 to 0.99",
        )

st.space("small")

# Row 2: ROC Curves, Precision-Recall Curves, and Calibration Analysis
r1, r2, r3 = st.columns(3)
with r1:
    with st.container(key="lg_chart_mp_roc"):
        section_header("ROC curves (locked test)", "All four saved churn models on 10,683 test rows.")
        opt_roc = base_chart_option(legend=True, tooltip_trigger="item")
        opt_roc["xAxis"] = axis_style("FPR", "value", min=0, max=1)
        opt_roc["yAxis"] = axis_style("TPR", "value", min=0, max=1)
        roc_series = [
            {
                "type": "line",
                "name": MODEL_DISPLAY_NAMES[fam].replace(" (Selected)", "").replace(" (Platt Calibrated)", ""),
                "showSymbol": False,
                "smooth": True,
                "lineStyle": {"width": 2.4 if fam == chosen_fam else 1.6, "color": SERIES_PALETTE[i]},
                "data": curves[fam]["roc"][["fpr", "tpr"]].values.tolist(),
            }
            for i, fam in enumerate(CHURN_FAMILIES)
        ]
        roc_series.append(
            {
                "type": "line",
                "name": "Random",
                "showSymbol": False,
                "lineStyle": {"type": "dashed", "width": 1.2, "color": COLORS["slate"]},
                "data": [[0, 0], [1, 1]],
            }
        )
        opt_roc["series"] = roc_series
        st.echarts_chart(opt_roc, height=300, key="mp_roc_chart", alt="ROC curves comparing the four churn models")

with r2:
    with st.container(key="lg_chart_mp_pr"):
        section_header("Precision-Recall curves", f"Test churn base rate = {float(y_test.mean()):.1%}.")
        opt_pr = base_chart_option(legend=True, tooltip_trigger="item")
        opt_pr["xAxis"] = axis_style("Recall", "value", min=0, max=1)
        opt_pr["yAxis"] = axis_style("Precision", "value", min=0.5, max=1)
        opt_pr["series"] = [
            {
                "type": "line",
                "name": MODEL_DISPLAY_NAMES[fam].replace(" (Selected)", "").replace(" (Platt Calibrated)", ""),
                "showSymbol": False,
                "smooth": True,
                "lineStyle": {"width": 2.4 if fam == chosen_fam else 1.6, "color": SERIES_PALETTE[i]},
                "data": curves[fam]["pr"][["recall", "precision"]].values.tolist(),
            }
            for i, fam in enumerate(CHURN_FAMILIES)
        ]
        st.echarts_chart(opt_pr, height=300, key="mp_pr_chart", alt="Precision-Recall curves comparing the four churn models")

with r3:
    with st.container(key="lg_chart_mp_cal"):
        section_header("Reliability / calibration curve", "10 quantile bins comparing predicted probability vs. observed churn rate.")
        opt_cal = base_chart_option(legend=True, tooltip_trigger="item")
        opt_cal["xAxis"] = axis_style("Mean Predicted p", "value", min=0, max=1)
        opt_cal["yAxis"] = axis_style("Observed Rate", "value", min=0, max=1)
        cal_series = [
            {
                "type": "line",
                "name": MODEL_DISPLAY_NAMES[fam].replace(" (Selected)", "").replace(" (Platt Calibrated)", ""),
                "symbolSize": 5,
                "lineStyle": {"width": 2.2 if fam == chosen_fam else 1.5, "color": SERIES_PALETTE[i]},
                "data": curves[fam]["calibration"][["mean_pred", "obs_rate"]].values.tolist(),
            }
            for i, fam in enumerate(CHURN_FAMILIES)
        ]
        cal_series.append(
            {
                "type": "line",
                "name": "Perfect",
                "showSymbol": False,
                "lineStyle": {"type": "dashed", "width": 1.2, "color": COLORS["slate"]},
                "data": [[0, 0], [1, 1]],
            }
        )
        opt_cal["series"] = cal_series
        st.echarts_chart(opt_cal, height=300, key="mp_cal_chart", alt="Calibration curves comparing predicted probabilities to empirical churn rates")

st.space("small")

# Row 3: Full Evaluation Tables (Churn Locked Test + Purchase Model + Segment Breakdown)
with st.container(key="lg_chart_mp_tables"):
    section_header(
        "Complete model evaluation tables",
        "All metrics sourced directly from tables/churn_test_results.csv, outer CV tables, and purchase_test_results.csv.",
    )
    tab_test, tab_outer, tab_purch, tab_seg = st.tabs(
        ["Churn Locked Test (with F1)", "Churn Outer CV", "Purchase Model", "Performance by Segment & SVM Cal."],
        on_change="rerun",
    )
    if tab_test.open:
        with tab_test:
            st.dataframe(
                test_tbl[
                    ["model_label", "threshold_rule", "threshold", "auc", "pr_auc", "precision", "recall", "f1", "brier", "ece", "cost", "tp", "fp", "fn", "tn"]
                ],
                hide_index=True,
                height=340,
                column_config={
                    "model_label": st.column_config.TextColumn("Model", pinned=True),
                    "threshold_rule": st.column_config.TextColumn("Rule"),
                    "threshold": st.column_config.NumberColumn("Thr", format="%.3f"),
                    "auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                    "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                    "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                    "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                    "f1": st.column_config.NumberColumn("F1", format="%.4f"),
                    "brier": st.column_config.NumberColumn("Brier", format="%.4f"),
                    "ece": st.column_config.NumberColumn("ECE", format="%.4f"),
                    "cost": st.column_config.NumberColumn("Cost", format="%d"),
                },
                alt="Locked test-set churn model comparison including computed F1 scores and confusion counts",
            )
    if tab_outer.open:
        with tab_outer:
            oc = outer_churn.copy()
            oc["Model"] = oc["family"].map(lambda f: MODEL_DISPLAY_NAMES.get(f, f))
            st.dataframe(
                oc[["Model", "auc", "pr_auc", "brier", "logloss", "ece", "cost_at_050", "cost_at_breakeven", "cost_at_inner_thr", "cost_std_across_folds"]],
                hide_index=True,
                alt="Outer forward-validation churn model comparison",
            )
    if tab_purch.open:
        with tab_purch:
            st.markdown("**Locked Test Set — Selected Purchase Model (Random Forest)**")
            st.dataframe(purch_test, hide_index=True, alt="Locked test set metrics for the selected Random Forest purchase model")
            st.markdown("**Outer Forward-Validation Comparison — Purchase Models**")
            st.dataframe(outer_purch, hide_index=True, alt="Outer forward-validation comparison across candidate purchase models")
    if tab_seg.open:
        with tab_seg:
            s_left, s_right = st.columns([1.3, 1.0])
            with s_left:
                st.markdown("**Selected Churn Model Performance by Business Segment**")
                seg_disp = seg_test.copy()
                seg_disp["Business Segment"] = seg_disp["segment_name"].map(map_segment_label)
                st.dataframe(
                    seg_disp[["Business Segment", "n", "churn_rate", "mean_p", "flagged", "cost"]],
                    hide_index=True,
                    alt="Churn test performance broken down by business customer segment",
                )
            with s_right:
                st.markdown("**RBF SVM Platt Calibration Impact**")
                st.dataframe(svm_cal, hide_index=True, alt="RBF SVM calibration comparison before and after Platt scaling")
