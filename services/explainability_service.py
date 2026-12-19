"""Dynamic Explainable AI service (SHAP, LIME, Permutation Importance, PDP/ICE).

Reproduces Notebook 06 (`06_explanations.ipynb`) dynamically for ANY selected
customer, snapshot, and churn model family—never reusing Customer 15098's saved
JSON when a different customer is inspected.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from services.data_service import (
    load_snapshots_final,
    load_xai_background,
)
from services.model_service import (
    load_churn_model,
    load_model_feature_cols,
)

FEATURE_LABELS: dict[str, str] = {
    "recency": "Recency (months since last order)",
    "never_purchased": "Has never purchased",
    "tenure": "Tenure (months since first seen)",
    "freq_3m": "Orders in last 3 months",
    "freq_6m": "Orders in last 6 months",
    "freq_all": "Total historical orders",
    "active_months_6": "Active months (last 6m)",
    "monetary_3m": "Spend in last 3 months (GBP)",
    "monetary_6m": "Spend in last 6 months (GBP)",
    "monetary_all": "Total historical spend (GBP)",
    "avg_order_value": "Average order value (GBP)",
    "visit_trend": "Order frequency trend (3m vs prior 3m)",
    "revenue_trend": "Spend trend (3m vs prior 3m)",
    "returns_3m": "Returns in last 3 months",
    "returns_6m": "Returns in last 6 months",
    "returns_all": "Total historical returns",
    "return_rate": "Share of orders returned",
    "hmm_engaged": "HMM P(Engaged)",
    "hmm_neutral": "HMM P(Neutral)",
    "hmm_at_risk": "HMM P(At-Risk)",
    "hmm_loglik_pm": "HMM log-likelihood per month",
}

NICE_PROSE: dict[str, str] = {
    "recency": "months since the last purchase",
    "never_purchased": "never having purchased",
    "tenure": "months since first appearing",
    "freq_3m": "orders in the last 3 months",
    "freq_6m": "orders in the last 6 months",
    "freq_all": "total orders",
    "active_months_6": "active months out of the last 6",
    "monetary_3m": "spend in the last 3 months",
    "monetary_6m": "spend in the last 6 months",
    "monetary_all": "total spend",
    "avg_order_value": "average order value",
    "visit_trend": "change in order frequency",
    "revenue_trend": "change in spend",
    "returns_3m": "returns in the last 3 months",
    "returns_6m": "returns in the last 6 months",
    "returns_all": "total returns",
    "return_rate": "share of orders returned",
    "hmm_engaged": "chance of being in the engaged state",
    "hmm_neutral": "chance of being in the neutral state",
    "hmm_at_risk": "chance of being in the at-risk state",
    "hmm_loglik_pm": "how typical the activity pattern is",
}


def feature_label(col: str) -> str:
    return FEATURE_LABELS.get(col, col)


@st.cache_data(show_spinner=False)
def _load_lime_background_matrix(seed: int = 42) -> np.ndarray:
    """Reproduce Notebook 06 LIME background sample (up to 3,000 dev rows)."""
    feats = load_model_feature_cols()
    snaps = load_snapshots_final()
    dev = snaps[snaps["split"] == "dev"].reset_index(drop=True)
    n = min(3000, len(dev))
    sample = dev.sample(n, random_state=seed)
    return sample[feats].values.astype(float)


@st.cache_data(show_spinner=False, max_entries=64)
def explain_customer(
    customer_id: int,
    snapshot: int = 22,
    model_family: str = "decision_tree",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate dynamic local SHAP and LIME explanations for a specific customer & model."""
    import lime.lime_tabular
    import shap

    feats = load_model_feature_cols()
    snaps = load_snapshots_final()
    match = snaps[(snaps["customer_id"] == int(customer_id)) & (snaps["snapshot"] == int(snapshot))]
    if match.empty:
        raise ValueError(f"Customer {customer_id} has no record at snapshot {snapshot}.")
    row = match.iloc[0]
    x = row[feats].values.astype(float)

    model = load_churn_model(None if model_family == "decision_tree" else model_family)

    def predict_churn_1d(arr: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(np.asarray(arr, dtype=float), columns=feats)
        return np.asarray(model.predict_proba(df_in)[:, 1], dtype=float)

    def predict_proba_2d(arr: np.ndarray) -> np.ndarray:
        p1 = predict_churn_1d(arr)
        return np.c_[1.0 - p1, p1]

    p_churn = float(predict_churn_1d(x[None, :])[0])

    # 1. Local SHAP using saved 100-row development background sample
    x_bg = load_xai_background()[feats].values.astype(float)
    masker = shap.maskers.Independent(x_bg, max_samples=len(x_bg))
    explainer = shap.explainers.Permutation(predict_churn_1d, masker, seed=seed)
    sv = explainer(x[None, :], max_evals=40 * len(feats) + 1)
    shap_vals = np.asarray(sv.values[0], dtype=float)
    base_value = float(sv.base_values[0])
    additivity_err = abs(base_value + float(shap_vals.sum()) - p_churn)

    # 2. Local LIME using Notebook 06 3,000-row development background
    x_lime_bg = _load_lime_background_matrix(seed=seed)
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        x_lime_bg,
        feature_names=feats,
        class_names=["stays", "churns"],
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )
    ex = lime_explainer.explain_instance(
        x,
        predict_proba_2d,
        num_features=len(feats),
        num_samples=3000,
        labels=(1,),
    )
    lime_map = dict(ex.as_map()[1])
    lime_rules = {feats[i]: rule for (rule, _), (i, _) in zip(ex.as_list(label=1), ex.as_map()[1])}
    lime_vals = np.array([float(lime_map.get(i, 0.0)) for i in range(len(feats))], dtype=float)
    lime_local_pred = float(ex.local_pred[0]) if hasattr(ex, "local_pred") and len(ex.local_pred) else p_churn
    lime_r2 = float(getattr(ex, "score", np.nan))

    # Build aligned comparison DataFrame
    comp = pd.DataFrame(
        {
            "feature": feats,
            "label": [feature_label(f) for f in feats],
            "value": x,
            "shap": shap_vals,
            "lime": lime_vals,
            "lime_rule": [lime_rules.get(f, f) for f in feats],
        }
    )
    comp["abs_shap"] = comp["shap"].abs()
    comp["abs_lime"] = comp["lime"].abs()
    comp["shap_rank"] = comp["abs_shap"].rank(ascending=False, method="min").astype(int)
    comp["lime_rank"] = comp["abs_lime"].rank(ascending=False, method="min").astype(int)
    comp["same_sign"] = (np.sign(comp["shap"]) == np.sign(comp["lime"])) | (
        (comp["abs_shap"] < 1e-6) & (comp["abs_lime"] < 1e-6)
    )
    comp = comp.sort_values("shap_rank").reset_index(drop=True)

    spearman_rho = float(comp["abs_shap"].corr(comp["abs_lime"], method="spearman"))
    top5_shap = set(comp.nsmallest(5, "shap_rank")["feature"])
    top5_lime = set(comp.nsmallest(5, "lime_rank")["feature"])
    top5_overlap = len(top5_shap & top5_lime)
    top8_same_sign = int(comp.head(8)["same_sign"].sum())

    # Plain-English narrative (matching Notebook 06 non-causal framing)
    up_rows = comp[comp["shap"] > 0.001].sort_values("shap", ascending=False).head(3)
    down_rows = comp[comp["shap"] < -0.001].sort_values("shap", ascending=True).head(2)
    up_txt = (
        "; ".join(
            f"{NICE_PROSE.get(r.feature, r.feature)} ({r.value:.3g}, +{r.shap * 100:.1f} pp)"
            for r in up_rows.itertuples()
        )
        or "no strongly positive risk drivers"
    )
    down_txt = (
        "; ".join(
            f"{NICE_PROSE.get(r.feature, r.feature)} ({r.value:.3g}, {r.shap * 100:.1f} pp)"
            for r in down_rows.itertuples()
        )
        or "no strong protective offsets"
    )
    narrative = (
        f"Customer {int(customer_id)} (snapshot {int(snapshot)}) has a {p_churn:.1%} predicted probability "
        f"of buying nothing in the next two months, compared with a {base_value:.1%} background average. "
        f"Main drivers pushing churn risk up: {up_txt}. "
        f"Factors pulling churn risk down: {down_txt}. "
        "Note: SHAP and LIME summarize model associations on historical behavior—they do not prove causality."
    )

    return {
        "customer_id": int(customer_id),
        "snapshot": int(snapshot),
        "model_family": model_family,
        "p_churn": p_churn,
        "base_value": base_value,
        "additivity_error": float(additivity_err),
        "lime_local_pred": lime_local_pred,
        "lime_r2": lime_r2,
        "spearman_rho": spearman_rho,
        "top5_overlap": top5_overlap,
        "top8_same_sign": top8_same_sign,
        "comparison": comp,
        "narrative": narrative,
        "segment_label": str(row.get("segment_label", "")),
        "hmm_state": str(row.get("hmm_state", "")),
    }


@st.cache_data(show_spinner=False, max_entries=32)
def compute_pdp_ice(
    feature: str,
    model_family: str = "decision_tree",
    n_customers: int = 350,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 1D Partial Dependence + sample ICE curves on month-22 customers."""
    feats = load_model_feature_cols()
    if feature not in feats:
        raise ValueError(f"Unknown feature: {feature}")
    snaps = load_snapshots_final()
    s22 = snaps[snaps["snapshot"] == 22].reset_index(drop=True)
    xb = s22.sample(min(n_customers, len(s22)), random_state=seed)[feats].reset_index(drop=True)
    model = load_churn_model(None if model_family == "decision_tree" else model_family)

    grid = np.unique(np.percentile(xb[feature].values, np.linspace(5, 95, 20)))
    curves = []
    for g in grid:
        xg = xb.copy()
        xg[feature] = g
        curves.append(np.asarray(model.predict_proba(xg)[:, 1], dtype=float))
    mat = np.asarray(curves, dtype=float)  # (len(grid), n_customers)

    pdp_df = pd.DataFrame(
        {
            "grid": np.round(grid, 4),
            "avg_p_churn": np.round(mat.mean(axis=1), 4),
            "p25": np.round(np.percentile(mat, 25, axis=1), 4),
            "p75": np.round(np.percentile(mat, 75, axis=1), 4),
        }
    )
    return {
        "feature": feature,
        "label": feature_label(feature),
        "pdp_df": pdp_df,
        "ice_sample": mat[:, : min(20, mat.shape[1])],
    }
