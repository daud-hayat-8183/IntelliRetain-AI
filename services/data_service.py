"""Cached data loading, schema alignment, and customer history services.

All paths are resolved relative to the project root via pathlib so the project
remains completely portable across machines.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import ir_policy as PL
import ir_utils as U

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
TABLES_DIR = ROOT_DIR / "tables"
FIGURES_DIR = ROOT_DIR / "figures"

# Verified against tables/segment_profiles.csv (Notebook 03 K=5 K-Means profiles)
SEGMENT_LABELS: dict[int, str] = {
    0: "Occasional Active Customers",
    1: "Lapsing Customers",
    2: "High-Value Regular Customers",
    3: "Return-Only Customers",
    4: "Dormant Customers",
}

SEGMENT_NAME_TO_LABEL: dict[str, str] = {
    f"Segment {k}": v for k, v in SEGMENT_LABELS.items()
}

SEGMENT_DESCRIPTIONS: dict[int, str] = {
    0: "Recent buyers (avg recency 0.8 mo) with moderate frequency (1.8 orders/6m) and ~67% baseline churn.",
    1: "Mid-tenure customers drifting inactive (avg recency 3.5 mo, ~73% churn); responsive to timely nudges.",
    2: "Core loyal base (avg 6.4 orders & GBP 3,582 spend/6m, 34% churn); highest value at risk.",
    3: "Tiny edge cohort (0.8% share) with zero recent purchases and return/cancellation activity only.",
    4: "Long-inactive accounts (avg recency 8.7 mo, near-zero 6m spend, ~88% churn).",
}

MONTH_LABELS: dict[int, str] = {
    1: "Dec 2009", 2: "Jan 2010", 3: "Feb 2010", 4: "Mar 2010",
    5: "Apr 2010", 6: "May 2010", 7: "Jun 2010", 8: "Jul 2010",
    9: "Aug 2010", 10: "Sep 2010", 11: "Oct 2010", 12: "Nov 2010",
    13: "Dec 2010", 14: "Jan 2011", 15: "Feb 2011", 16: "Mar 2011",
    17: "Apr 2011", 18: "May 2011", 19: "Jun 2011", 20: "Jul 2011",
    21: "Aug 2011", 22: "Sep 2011", 23: "Oct 2011", 24: "Nov 2011",
}


def map_segment_label(value: Any) -> str:
    """Convert raw segment ID (0..4) or 'Segment k' string to business label."""
    if pd.isna(value):
        return "Unassigned"
    if isinstance(value, (int, np.integer)):
        return SEGMENT_LABELS.get(int(value), f"Segment {int(value)}")
    text = str(value).strip()
    if text in SEGMENT_NAME_TO_LABEL:
        return SEGMENT_NAME_TO_LABEL[text]
    if text.isdigit():
        return SEGMENT_LABELS.get(int(text), text)
    return text


def format_month(month_idx: int) -> str:
    """Map 1-indexed dataset month (1..24) to human calendar label."""
    return MONTH_LABELS.get(int(month_idx), f"Month {int(month_idx)}")


def format_roi(roi_value: float | None) -> str:
    """Format ROI safely as N/A whenever spend is zero or ROI is NaN/None."""
    if roi_value is None:
        return "N/A"
    try:
        val = float(roi_value)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(val) or math.isinf(val):
        return "N/A"
    return f"{val:,.1f}%"


@st.cache_data(show_spinner=False)
def load_customers() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "customers.csv")
    df["customer_id"] = df["customer_id"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_behavior() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "behavior.csv")
    df["customer_id"] = df["customer_id"].astype(int)
    df["month"] = df["month"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_returns() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "returns.csv")
    df["customer_id"] = df["customer_id"].astype(int)
    df["month"] = df["month"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_products() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "products.csv")


@st.cache_data(show_spinner=False)
def load_snapshots_final() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "snapshots_final.csv.gz")
    df["customer_id"] = df["customer_id"].astype(int)
    df["snapshot"] = df["snapshot"].astype(int)
    df["segment_label"] = df["segment"].map(SEGMENT_LABELS).fillna(df["segment_name"])
    return df


@st.cache_data(show_spinner=False)
def load_predictions_test() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "predictions_test.csv.gz")
    df["customer_id"] = df["customer_id"].astype(int)
    df["snapshot"] = df["snapshot"].astype(int)
    df["segment_label"] = df["segment"].map(SEGMENT_LABELS).fillna(df["segment_name"])
    df["risk_id"] = PL.risk_from_prob(df["p_churn"].values)
    df["risk_label"] = [PL.RISK_NAMES[int(r)] for r in df["risk_id"]]
    return df


@st.cache_data(show_spinner=False)
def load_predictions_dev_oof() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "predictions_dev_oof.csv.gz")
    df["customer_id"] = df["customer_id"].astype(int)
    df["snapshot"] = df["snapshot"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_allocation(scenario: str = "base") -> pd.DataFrame:
    filename = (
        "allocation_month1_base.csv.gz"
        if scenario == "base"
        else "allocation_month1_budget_cut.csv.gz"
    )
    df = pd.read_csv(DATA_DIR / filename)
    df["customer_id"] = df["customer_id"].astype(int)
    df["segment_label"] = df["segment_name"].map(map_segment_label)
    return df


@st.cache_data(show_spinner=False)
def load_xai_background() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "xai_background.csv.gz")


@st.cache_data(show_spinner=False)
def load_table(table_name: str) -> pd.DataFrame:
    path = TABLES_DIR / (table_name if table_name.endswith(".csv") else f"{table_name}.csv")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_executive_summary() -> dict[str, Any]:
    raw = (TABLES_DIR / "executive_summary.json").read_text(encoding="utf-8")
    return json.loads(raw)


@st.cache_data(show_spinner=False)
def load_dataset_inventory() -> pd.DataFrame:
    """Inspect real on-disk datasets without loading the 42MB transactions file into RAM."""
    rows = []
    specs = [
        ("customers.csv", "Customer master (Online Retail II adapted)"),
        ("behavior.csv", "Monthly customer behavioral panel (months 1–24)"),
        ("transactions.csv", "Cleaned positive sales line items"),
        ("products.csv", "Product catalog with assumed 60% unit cost (40% margin)"),
        ("returns.csv", "Return & cancellation events (proxy for complaints)"),
        ("snapshots.csv.gz", "Leakage-safe behavioral feature snapshots (months 6–22)"),
        ("snapshots_seg.csv.gz", "Snapshots enriched with PCA + K-Means (K=5) segments"),
        ("snapshots_final.csv.gz", "Final modeling panel with HMM filtered states"),
        ("predictions_dev_oof.csv.gz", "Out-of-fold development predictions (outer folds)"),
        ("predictions_test.csv.gz", "Locked test predictions (snapshots 21–22)"),
        ("allocation_month1_base.csv.gz", "Month-1 Q-learning allocation (PKR 500k cap)"),
        ("allocation_month1_budget_cut.csv.gz", "Month-1 Q-learning allocation (-40% / PKR 300k)"),
        ("xai_background.csv.gz", "100-row development background sample for SHAP"),
    ]
    for fname, role in specs:
        p = DATA_DIR / fname
        exists = p.exists()
        size_mb = p.stat().st_size / (1024 * 1024) if exists else 0.0
        if exists and fname != "transactions.csv":
            df = pd.read_csv(p)
            n_rows = len(df)
            n_cols = len(df.columns)
        elif exists:
            # Fast line count without pandas memory overhead
            with p.open("rb") as fh:
                n_rows = sum(1 for _ in fh) - 1
            n_cols = len(pd.read_csv(p, nrows=1).columns)
        else:
            n_rows, n_cols = 0, 0
        rows.append(
            {
                "file": fname,
                "role": role,
                "rows": n_rows,
                "columns": n_cols,
                "size_mb": round(size_mb, 2),
                "present": exists,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_snapshot_view(snapshot: int = 22) -> pd.DataFrame:
    """Return deduplicated snapshot-level customer table joined strictly on (customer_id, snapshot).

    For test snapshots (21, 22), joins saved test predictions. For snapshot 22,
    also merges the full-population base allocation columns.
    Never exposes future target columns as pre-prediction inputs.
    """
    snaps = load_snapshots_final()
    snap_df = snaps[snaps["snapshot"] == int(snapshot)].copy()
    customers = load_customers()[["customer_id", "first_month", "first_purchase_month", "country"]]

    merged = snap_df.merge(customers, on="customer_id", how="left", validate="one_to_one")

    preds = load_predictions_test()
    preds_snap = preds[preds["snapshot"] == int(snapshot)][
        ["customer_id", "snapshot", "p_churn", "p_purchase", "flag_churn", "risk_id", "risk_label"]
    ]
    if len(preds_snap) > 0:
        merged = merged.merge(
            preds_snap,
            on=["customer_id", "snapshot"],
            how="left",
            validate="one_to_one",
        )
    else:
        # Score historical non-test snapshots dynamically via saved models
        from services.model_service import score_snapshot_dataframe

        scored = score_snapshot_dataframe(merged)
        merged["p_churn"] = scored["p_churn"].values
        merged["p_purchase"] = scored["p_purchase"].values
        merged["flag_churn"] = scored["flag_churn"].values
        merged["risk_id"] = PL.risk_from_prob(merged["p_churn"].values)
        merged["risk_label"] = [PL.RISK_NAMES[int(r)] for r in merged["risk_id"]]

    if int(snapshot) == 22:
        alloc = load_allocation("base")[
            [
                "customer_id",
                "action",
                "cost",
                "exp_incremental_contribution_1step",
                "exp_net_1step",
                "q_advantage",
            ]
        ]
        merged = merged.merge(alloc, on="customer_id", how="left", validate="one_to_one")

    return merged.sort_values("customer_id").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_monthly_activity_trends() -> pd.DataFrame:
    beh = load_behavior()
    agg = (
        beh.groupby("month", as_index=False)
        .agg(
            active_customers=("visits", lambda s: int((s > 0).sum())),
            total_customers=("customer_id", "nunique"),
            total_visits=("visits", "sum"),
            total_revenue=("revenue", "sum"),
            total_contribution=("contribution", "sum"),
            total_returns=("returns", "sum"),
        )
        .sort_values("month")
    )
    agg["month_label"] = agg["month"].map(format_month)
    agg["active_rate"] = agg["active_customers"] / agg["total_customers"].clip(lower=1)
    return agg


@st.cache_data(show_spinner=False)
def load_feature_correlation_matrix() -> pd.DataFrame:
    snaps = load_snapshots_final()
    dev = snaps[snaps["split"] == "dev"]
    cols = [c for c in U.FEATURE_COLS if c in dev.columns] + [
        c for c in ["hmm_engaged", "hmm_neutral", "hmm_at_risk", "hmm_loglik_pm"] if c in dev.columns
    ]
    return dev[cols].corr()


@st.cache_data(show_spinner=False, max_entries=128)
def get_customer_timeline(customer_id: int) -> dict[str, Any]:
    """Return full monthly behavior, HMM filtered trajectory, and return records for one customer."""
    cid = int(customer_id)
    customers = load_customers()
    crow = customers[customers["customer_id"] == cid]
    if crow.empty:
        return {"found": False, "customer_id": cid}
    cinfo = crow.iloc[0].to_dict()
    first_month = int(cinfo["first_month"])

    beh = load_behavior()
    cbeh = beh[beh["customer_id"] == cid].sort_values("month").copy()
    # Ensure full 1..24 grid for clean HMM forward filtering matching ir_utils.forward_filter
    grid = pd.DataFrame({"month": np.arange(1, U.N_MONTHS + 1, dtype=int)})
    cbeh = grid.merge(cbeh, on="month", how="left")
    for col in ["visits", "items", "revenue", "contribution", "returns"]:
        cbeh[col] = cbeh[col].fillna(0.0)
    obs = U.signal_index(cbeh["visits"].values)[None, :]
    filt, loglik = U.forward_filter(obs, np.array([first_month], dtype=int))

    cbeh["month_label"] = cbeh["month"].map(format_month)
    cbeh["signal_code"] = ["L" if o == 0 else ("M" if o == 1 else "H") for o in obs[0]]
    cbeh["p_engaged"] = filt[0, :, 0]
    cbeh["p_neutral"] = filt[0, :, 1]
    cbeh["p_at_risk"] = filt[0, :, 2]
    cbeh["cum_loglik"] = loglik[0, :]
    inferred_states = []
    for i in range(len(cbeh)):
        if np.isnan(filt[0, i, 0]):
            inferred_states.append("not_yet_active")
        else:
            inferred_states.append(U.STATES[int(np.argmax(filt[0, i]))])
    cbeh["inferred_state"] = inferred_states

    # Compute Greedy vs Viterbi on active sequence from first_month..24
    active_obs = obs[0, first_month - 1 :]
    viterbi_path, viterbi_ll = U.viterbi(active_obs)
    greedy_p = U.greedy_path(active_obs)
    viterbi_full = ["not_yet_active"] * (first_month - 1) + [U.STATES[int(s)] for s in viterbi_path]
    greedy_full = ["not_yet_active"] * (first_month - 1) + [U.STATES[int(s)] for s in greedy_p]
    cbeh["greedy_state"] = greedy_full
    cbeh["viterbi_state"] = viterbi_full

    rets = load_returns()
    crets = rets[rets["customer_id"] == cid].sort_values("month").copy()
    if len(crets) > 0:
        crets["month_label"] = crets["month"].map(format_month)

    snaps = load_snapshots_final()
    csnaps = snaps[snaps["customer_id"] == cid].sort_values("snapshot").copy()

    return {
        "found": True,
        "customer_id": cid,
        "info": cinfo,
        "behavior": cbeh,
        "returns": crets,
        "snapshots": csnaps,
        "viterbi_loglik": float(viterbi_ll),
        "agree_rate": float(np.mean(greedy_p == viterbi_path)) if len(active_obs) else 1.0,
    }
