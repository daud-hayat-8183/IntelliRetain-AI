"""Page 3 — Data Quality & Exploratory Data Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.charts import COLORS, render_bar_chart, render_heatmap, render_line_chart
from frontend.components import (
    methodology_callout,
    page_header,
    render_kpi_grid,
    section_header,
)
from services.data_service import (
    format_month,
    load_dataset_inventory,
    load_feature_correlation_matrix,
    load_monthly_activity_trends,
    load_table,
)

inventory = load_dataset_inventory()
cleaning = load_table("cleaning_reconciliation")
missingness = load_table("audit_missingness").rename(columns={"Unnamed: 0": "column"})
iqr = load_table("audit_iqr")
class_bal = load_table("class_balance")
fwd_design = load_table("forward_validation_design")
trends = load_monthly_activity_trends()
corr_mat = load_feature_correlation_matrix()

raw_rows = int(cleaning.loc[cleaning["step"] == "raw", "rows"].iloc[0])
sales_rows = int(cleaning.loc[cleaning["step"].str.contains("sales", case=False), "rows"].iloc[0])
return_rows = int(cleaning.loc[cleaning["step"].str.contains("return", case=False), "rows"].iloc[0])
missing_cid_pct = float(missingness.loc[missingness["column"] == "customer_id", "share_missing"].iloc[0])

page_header(
    "Data Quality & Exploratory Data",
    "Complete ingestion audit, cleaning reconciliation, outlier profile, temporal class balance, feature correlations, and leakage-prevention architecture from Notebooks 01 & 02.",
    pills=[
        ("Online Retail II (UCI) Adapted", "info"),
        ("Dec 2009 – Nov 2011 (24 Months)", "indigo"),
        ("Leakage Gap: 2 Snapshots", "success"),
    ],
)

# Academic transparency callout (Section 6 requirements)
methodology_callout(
    "Dataset Substitution & Academic Confirmation Note",
    "This backend uses the adapted UCI Online Retail II dataset rather than the original synthetic starter schema. "
    "Files `interventions.csv` and `complaints.csv` do not exist in this dataset (so `starter.load()` intentionally "
    "fails validation and has been preserved unmodified). Return/cancellation events (`returns.csv`, 17,586 rows) serve "
    "as behavioral proxies for complaints, and contribution uses an assumed 40% gross margin (`MARGIN = 0.40`). "
    "Confirm instructor approval of the adapted dataset for final grading.",
    variant="warning",
)

render_kpi_grid(
    [
        {
            "label": "Raw Source Records",
            "value": f"{raw_rows:,}",
            "sub": "Original Online Retail II lines",
            "accent": "cyan",
        },
        {
            "label": "Cleaned Sales Lines",
            "value": f"{sales_rows:,}",
            "sub": f"{sales_rows / raw_rows:.1%} retained across months 1–24",
            "accent": "success",
        },
        {
            "label": "Return / Cancel Proxy Lines",
            "value": f"{return_rows:,}",
            "sub": "Negative-quantity cancellations (proxy)",
            "accent": "warning",
        },
        {
            "label": "Missing Customer ID (Raw)",
            "value": f"{missing_cid_pct:.1%}",
            "sub": "243,007 guest lines dropped before modeling",
            "accent": "danger",
        },
    ]
)

# Row 1: Cleaning Reconciliation & Missingness Audit
c1, c2 = st.columns([1.25, 1.0])
with c1:
    with st.container(key="lg_chart_dq_clean"):
        section_header(
            "Cleaning reconciliation funnel",
            "Exact row counts and net value (GBP) preserved at each Notebook 01 stage.",
        )
        clean_plot = cleaning[["step", "rows"]].rename(columns={"step": "Step", "rows": "Records"})
        render_bar_chart(
            clean_plot,
            x="Step",
            y="Records",
            horizontal=True,
            y_name="Row count",
            colors=[COLORS["cyan"]],
            height=280,
            key="dq_clean_bar",
            alt="Row counts across each data cleaning reconciliation step from raw to sales and returns",
        )
with c2:
    with st.container(key="lg_chart_dq_miss"):
        section_header(
            "Raw missing-value audit",
            "Columns inspected prior to cleaning (customer_id missingness = 22.8%, description = 0.4%).",
        )
        miss_disp = missingness.copy()
        miss_disp["share_pct"] = miss_disp["share_missing"] * 100.0
        st.dataframe(
            miss_disp[["column", "n_missing", "share_pct"]],
            hide_index=True,
            height=280,
            column_config={
                "column": st.column_config.TextColumn("Column"),
                "n_missing": st.column_config.NumberColumn("Missing Rows", format="%d"),
                "share_pct": st.column_config.ProgressColumn("Missing %", min_value=0.0, max_value=100.0, format="%.2f%%"),
            },
            alt="Missing value count and share per raw column",
        )

st.space("small")

# Row 2: Class Balance Over Time & Monthly Activity
c3, c4 = st.columns(2)
with c3:
    with st.container(key="lg_chart_dq_balance"):
        section_header(
            "Churn & purchase class balance across snapshots",
            "Churn = zero invoices in BOTH t+1 and t+2. Purchase = ≥1 invoice in t+1.",
        )
        bal_df = class_bal.copy()
        bal_df["Snapshot"] = bal_df["snapshot"].map(lambda s: f"S{int(s)} ({format_month(int(s))[:3]})")
        bal_df["Churn Rate"] = bal_df["y_churn"].round(4)
        bal_df["Purchase Rate"] = bal_df["y_purchase"].round(4)
        render_line_chart(
            bal_df[["Snapshot", "Churn Rate", "Purchase Rate"]],
            x="Snapshot",
            y=["Churn Rate", "Purchase Rate"],
            y_name="Target Share",
            y_min=0.0,
            y_max=1.0,
            colors=[COLORS["danger"], COLORS["success"]],
            height=290,
            key="dq_balance_line",
            alt="Churn and purchase target class rates across snapshots 6 through 22",
        )
with c4:
    with st.container(key="lg_chart_dq_rev"):
        section_header(
            "Monthly sales revenue & contribution (GBP)",
            "Strong Q4 seasonality (Nov 2010 & Nov 2011 spikes); Dec 2011 partial month excluded.",
        )
        rev_plot = trends[["month_label", "total_revenue", "total_contribution"]].rename(
            columns={"month_label": "Month", "total_revenue": "Revenue (GBP)", "total_contribution": "Contribution 40% (GBP)"}
        )
        render_line_chart(
            rev_plot,
            x="Month",
            y=["Revenue (GBP)", "Contribution 40% (GBP)"],
            y_name="GBP",
            area=True,
            colors=[COLORS["cyan"], COLORS["success"]],
            height=290,
            key="dq_rev_line",
            alt="Monthly total revenue and 40 percent assumed contribution in GBP over 24 months",
        )

st.space("small")

# Row 3: Feature Correlation Matrix (Development Split)
with st.container(key="lg_chart_dq_corr"):
    section_header(
        "Development feature correlation matrix (21 modeling features)",
        "Computed strictly on development snapshots (6–18). High collinearity among frequency/monetary windows motivates group permutation importance.",
    )
    cols = list(corr_mat.columns)
    render_heatmap(
        corr_mat.values,
        x_labels=cols,
        y_labels=cols,
        vmin=-1.0,
        vmax=1.0,
        color_stops=["#FF727E", "#4A2236", "#0D1A2D", "#1E5686", "#72DDF7"],
        precision=2,
        height=490,
        key="dq_corr_heatmap",
        alt="Correlation heatmap across the 21 modeling features on development snapshots",
    )

st.space("small")

# Row 4: IQR Outlier Profile, Forward Validation Design, and Dataset Inventory
d1, d2 = st.columns([1.05, 1.0])
with d1:
    with st.container(key="lg_chart_dq_iqr"):
        section_header(
            "IQR outlier audit (heavy right-tail wholesale orders)",
            "Wholesale bulk orders justify signed-log1p transformation rather than dropping valid high-value accounts.",
        )
        iqr_disp = iqr.copy()
        iqr_disp["share_above_pct"] = iqr_disp["share_above_fence"] * 100.0
        st.dataframe(
            iqr_disp[["column", "q1", "q3", "upper_fence", "share_above_pct", "max"]],
            hide_index=True,
            height=210,
            column_config={
                "column": st.column_config.TextColumn("Variable"),
                "q1": st.column_config.NumberColumn("Q1", format="%.2f"),
                "q3": st.column_config.NumberColumn("Q3", format="%.2f"),
                "upper_fence": st.column_config.NumberColumn("Upper Fence", format="%.2f"),
                "share_above_pct": st.column_config.NumberColumn("> Fence %", format="%.2f%%"),
                "max": st.column_config.NumberColumn("Max", format="%,.2f"),
            },
            alt="IQR fence and outlier share statistics across transaction and monthly revenue metrics",
        )
with d2:
    with st.container(key="lg_chart_dq_leakage"):
        section_header(
            "Leakage-prevention & forward validation design",
            "Dev snapshots 6–18 · Gap 19–20 excluded · Locked test 21–22. Every split honors LABEL_GAP = 2.",
        )
        st.dataframe(
            fwd_design,
            hide_index=True,
            height=210,
            alt="Nested forward validation folds verifying strict 2-snapshot label gap",
        )

with st.container(key="lg_chart_dq_inventory"):
    section_header(
        "Workspace dataset inventory",
        "Live programmatic verification of all data artifacts in data/.",
    )
    st.dataframe(
        inventory,
        hide_index=True,
        height=310,
        column_config={
            "file": st.column_config.TextColumn("File"),
            "role": st.column_config.TextColumn("Role in Pipeline"),
            "rows": st.column_config.NumberColumn("Rows", format="%d"),
            "columns": st.column_config.NumberColumn("Columns", format="%d"),
            "size_mb": st.column_config.NumberColumn("Size (MB)", format="%.2f"),
            "present": st.column_config.CheckboxColumn("Present"),
        },
        alt="Inventory of all 13 datasets present in the workspace data directory",
    )
