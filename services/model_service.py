"""Model loading, evaluation metrics, threshold analysis, and PCA/K-Means services.

Preserves all original trained joblib artifacts without retraining or altering
preprocessing. Always feeds raw ordered feature columns into saved Pipelines /
CalibratedSVM so preprocessing is never applied twice.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

# Required imports so joblib deserializes FunctionTransformer(signed_log1p) & CalibratedSVM
import ir_models as MD  # noqa: F401
import ir_utils as U
from services.data_service import (
    MODELS_DIR,
    SEGMENT_LABELS,
    load_predictions_test,
    load_snapshots_final,
    load_table,
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree (Selected)",
    "random_forest": "Random Forest",
    "rbf_svm": "RBF SVM (Platt Calibrated)",
    "rbf_svm (raw sigmoid, uncalibrated)": "RBF SVM (Uncalibrated)",
}

CHURN_FAMILIES: list[str] = [
    "decision_tree",
    "logistic_regression",
    "random_forest",
    "rbf_svm",
]


def compute_f1(precision: float, recall: float) -> float:
    """Compute F1 = 2 * P * R / (P + R) safely handling division by zero."""
    denom = float(precision) + float(recall)
    if denom <= 0.0:
        return 0.0
    return float(2.0 * float(precision) * float(recall) / denom)


@st.cache_data(show_spinner=False)
def load_decision_config() -> dict[str, Any]:
    return json.loads((MODELS_DIR / "decision_config.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_feature_cols() -> list[str]:
    return json.loads((MODELS_DIR / "model_feature_cols.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_base_feature_cols() -> list[str]:
    return json.loads((MODELS_DIR / "feature_cols.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_churn_model(family: str | None = None) -> Any:
    """Load the frozen selected churn model or a specific family artifact."""
    path = (
        MODELS_DIR / "churn_model.joblib"
        if family is None
        else MODELS_DIR / f"churn_{family}.joblib"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path)


@st.cache_resource(show_spinner=False)
def load_purchase_model() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODELS_DIR / "purchase_model.joblib")


@st.cache_resource(show_spinner=False)
def load_segmentation_bundle() -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODELS_DIR / "segmentation.joblib")


def score_snapshot_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Score a snapshot DataFrame with the frozen churn and purchase models."""
    feats = load_model_feature_cols()
    cfg = load_decision_config()
    thr = float(cfg["churn_threshold"])
    churn_model = load_churn_model(None)
    purch_model = load_purchase_model()

    X = df[feats]
    p_churn = np.asarray(churn_model.predict_proba(X)[:, 1], dtype=float)
    p_purch = np.asarray(purch_model.predict_proba(X)[:, 1], dtype=float)
    return pd.DataFrame(
        {
            "p_churn": p_churn,
            "p_purchase": p_purch,
            "flag_churn": (p_churn >= thr).astype(int),
        },
        index=df.index,
    )


@st.cache_data(show_spinner=False)
def get_churn_test_results_enriched() -> pd.DataFrame:
    """Load saved locked test results and append computed F1 scores."""
    df = load_table("churn_test_results").copy()
    df["f1"] = [compute_f1(p, r) for p, r in zip(df["precision"], df["recall"])]
    df["model_label"] = df["family"].map(lambda f: MODEL_DISPLAY_NAMES.get(f, f))
    return df


@st.cache_data(show_spinner=False)
def get_all_churn_test_predictions() -> pd.DataFrame:
    """Generate locked test-set probabilities for all four saved churn models."""
    snaps = load_snapshots_final()
    preds_saved = load_predictions_test()
    feats = load_model_feature_cols()

    test_df = snaps[snaps["split"] == "test"].merge(
        preds_saved[["customer_id", "snapshot", "p_churn", "p_purchase"]],
        on=["customer_id", "snapshot"],
        how="inner",
        validate="one_to_one",
    )
    out = test_df[["customer_id", "snapshot", "segment", "segment_label", "y_churn", "y_purchase", "p_purchase"]].copy()
    X_test = test_df[feats]
    for fam in CHURN_FAMILIES:
        model = load_churn_model(fam)
        out[f"p_{fam}"] = np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)
    out["p_selected_saved"] = test_df["p_churn"].values
    return out


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    c_fp: int = 2,
    c_fn: int = 9,
) -> dict[str, Any]:
    """Dynamically compute confusion matrix, precision, recall, F1, and classification cost."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    flag = p >= float(threshold)

    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum((~flag) & (y == 1)))
    tn = int(np.sum((~flag) & (y == 0)))
    n = max(len(y), 1)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = compute_f1(precision, recall)
    accuracy = (tp + tn) / n
    cost = int(c_fp * fp + c_fn * fn)
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "flagged": tp + fp,
        "flag_rate": (tp + fp) / n,
        "cost": cost,
        "cost_per_customer": cost / n,
        "cost_per_1000": (cost / n) * 1000.0,
    }


@st.cache_data(show_spinner=False)
def compute_cost_vs_threshold(family: str, c_fp: int = 2, c_fn: int = 9) -> pd.DataFrame:
    preds = get_all_churn_test_predictions()
    y = preds["y_churn"].values
    p = preds[f"p_{family}"].values
    grid = np.linspace(0.01, 0.99, 99)
    rows = []
    for thr in grid:
        res = evaluate_threshold(y, p, float(thr), c_fp=c_fp, c_fn=c_fn)
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "total_cost": res["cost"],
                "cost_per_1000": round(res["cost_per_1000"], 2),
                "precision": round(res["precision"], 4),
                "recall": round(res["recall"], 4),
                "f1": round(res["f1"], 4),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compute_roc_pr_curves() -> dict[str, dict[str, pd.DataFrame]]:
    """Compute cleanly downsampled ROC, PR, and 10-bin calibration curves for all 4 churn models."""
    preds = get_all_churn_test_predictions()
    y = preds["y_churn"].values
    out: dict[str, dict[str, pd.DataFrame]] = {}

    for fam in CHURN_FAMILIES:
        p = preds[f"p_{fam}"].values
        fpr, tpr, _ = roc_curve(y, p)
        if len(fpr) > 120:
            idx = np.linspace(0, len(fpr) - 1, 120, dtype=int)
            fpr, tpr = fpr[idx], tpr[idx]
        roc_df = pd.DataFrame({"fpr": np.round(fpr, 4), "tpr": np.round(tpr, 4)})

        prec, rec, _ = precision_recall_curve(y, p)
        if len(prec) > 120:
            idx = np.linspace(0, len(prec) - 1, 120, dtype=int)
            prec, rec = prec[idx], rec[idx]
        pr_df = pd.DataFrame({"recall": np.round(rec, 4), "precision": np.round(prec, 4)})

        # Quantile calibration bins (matching ir_models.ece)
        edges = np.quantile(p, np.linspace(0, 1, 11))
        edges[-1] += 1e-9
        cal_rows = []
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
            mask = (p >= lo) & (p < hi)
            if mask.any():
                cal_rows.append(
                    {
                        "bin": b,
                        "mean_pred": round(float(p[mask].mean()), 4),
                        "obs_rate": round(float(y[mask].mean()), 4),
                        "count": int(mask.sum()),
                    }
                )
        cal_df = pd.DataFrame(cal_rows)
        out[fam] = {"roc": roc_df, "pr": pr_df, "calibration": cal_df}
    return out


@st.cache_data(show_spinner=False)
def get_pca_analysis_data(max_points: int = 2400) -> dict[str, Any]:
    """Extract PCA variance ratios and real PC1/PC2 scatter coordinates from segmentation.joblib."""
    seg = load_segmentation_bundle()
    pca = seg["pca"]
    scaler = seg["scaler"]
    sfeats = list(seg["features"])

    var_ratio = np.asarray(pca.explained_variance_ratio_, dtype=float)
    cum_var = np.cumsum(var_ratio)
    var_df = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(var_ratio))],
            "explained_variance": np.round(var_ratio, 4),
            "cumulative_variance": np.round(cum_var, 4),
        }
    )

    # Project latest snapshot (month 22) using saved pipeline
    snaps = load_snapshots_final()
    s22 = snaps[snaps["snapshot"] == 22].copy()
    if len(s22) > max_points:
        s22 = s22.sample(max_points, random_state=42).reset_index(drop=True)
    X_log = U.signed_log1p(s22[sfeats].values)
    X_scaled = scaler.transform(X_log)
    Z = pca.transform(X_scaled)
    scatter_df = pd.DataFrame(
        {
            "customer_id": s22["customer_id"].values,
            "pc1": np.round(Z[:, 0], 4),
            "pc2": np.round(Z[:, 1], 4),
            "segment": s22["segment"].values.astype(int),
            "segment_label": s22["segment"].map(SEGMENT_LABELS).values,
            "monetary_6m": np.round(s22["monetary_6m"].values, 2),
            "recency": np.round(s22["recency"].values, 2),
            "freq_6m": np.round(s22["freq_6m"].values, 2),
        }
    )
    return {
        "n_components": int(pca.n_components_),
        "retained_variance": float(cum_var[-1]),
        "variance_df": var_df,
        "scatter_df": scatter_df,
        "n_clusters": int(seg["kmeans"].n_clusters),
        "features": sfeats,
    }
