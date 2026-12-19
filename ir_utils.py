"""IntelliRetain AI - shared helpers (used by the notebooks and later by the Streamlit app).

Adapted for the Online Retail II (UCI) dataset. Keep this file in the same Drive folder as the notebooks.
"""
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# Configuration / assumptions (document every one of these in your report)
# ----------------------------------------------------------------------------------------------
N_MONTHS = 24            # month 1 = Dec 2009 ... month 24 = Nov 2011 (Dec 2011 is partial -> dropped)
MARGIN = 0.40            # ASSUMPTION: the dataset has no unit cost, so contribution = 40% of revenue
SIGNAL_CUTS = (1, 3)     # ASSUMPTION: invoices in month <1 -> L, 1-2 -> M, >=3 -> H
SNAP_FIRST, SNAP_LAST = 6, 22
DEV = (6, 18)            # development snapshots
GAP = (19, 20)           # gap (excluded)
TEST = (21, 22)          # locked test

# ----------------------------------------------------------------------------------------------
# Fixed HMM (from Data_Dictionary.md). State order: engaged, neutral, at_risk. Emissions: L, M, H.
# ----------------------------------------------------------------------------------------------
STATES = ["engaged", "neutral", "at_risk"]
PI = np.array([0.55, 0.30, 0.15])
A = np.array([[0.78, 0.18, 0.04],
              [0.18, 0.62, 0.20],
              [0.06, 0.19, 0.75]])
B = np.array([[0.08, 0.25, 0.67],
              [0.30, 0.48, 0.22],
              [0.74, 0.21, 0.05]])


def signal_index(visits):
    """Map monthly invoice counts to 0=L, 1=M, 2=H."""
    return np.digitize(np.asarray(visits), SIGNAL_CUTS)


def split_name(t):
    if DEV[0] <= t <= DEV[1]:
        return "dev"
    if GAP[0] <= t <= GAP[1]:
        return "gap"
    if TEST[0] <= t <= TEST[1]:
        return "test"
    return "unused"


def signed_log1p(X):
    X = np.asarray(X, dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))


# ----------------------------------------------------------------------------------------------
# HMM
# ----------------------------------------------------------------------------------------------
def forward_filter(obs, first, A=A, B=B, PI=PI):
    """Scaled forward algorithm, vectorised over customers.

    obs   : (n, T) ints in {0,1,2}  (L/M/H) for months 1..T
    first : (n,) first active month (1-indexed). The filter starts at that month with PI as the
            prior; months before it are NaN (the customer is not yet known).
    Returns filt (n, T, 3) filtered posteriors P(state_t | obs_1..t) and
            loglik (n, T) cumulative log-likelihood log P(obs_1..t).
    Only signals up to month t are ever used for the posterior at month t.
    """
    n, T = obs.shape
    filt = np.full((n, T, 3), np.nan)
    loglik = np.zeros((n, T))
    alpha = np.tile(PI, (n, 1))
    run = np.zeros(n)
    for m in range(1, T + 1):
        j = m - 1
        started = first < m
        active = first <= m
        prior = np.where(started[:, None], alpha @ A, PI)
        unnorm = prior * B[:, obs[:, j]].T
        c = unnorm.sum(axis=1)
        post = unnorm / c[:, None]
        alpha = np.where(active[:, None], post, alpha)
        run = run + np.where(active, np.log(c), 0.0)
        filt[active, j] = post[active]
        loglik[:, j] = run
    return filt, loglik


def forward_unscaled(seq, A=A, B=B, PI=PI):
    """Textbook (unscaled) forward recursion for ONE sequence - used only to cross-check."""
    alpha = PI * B[:, seq[0]]
    for o in seq[1:]:
        alpha = (alpha @ A) * B[:, o]
    return alpha.sum()


def greedy_path(seq, A=A, B=B, PI=PI):
    """Greedy (online) decoding: at each step take the most likely state under the filtered posterior."""
    f, _ = forward_filter(np.asarray(seq)[None, :], np.array([1]), A, B, PI)
    return f[0].argmax(axis=1)


def viterbi(seq, A=A, B=B, PI=PI):
    """Viterbi decoding in log space (uses the whole prefix - for comparison only, never a feature)."""
    T = len(seq)
    logA, logB, logPI = np.log(A), np.log(B), np.log(PI)
    delta = np.zeros((T, 3))
    psi = np.zeros((T, 3), dtype=int)
    delta[0] = logPI + logB[:, seq[0]]
    for t in range(1, T):
        cand = delta[t - 1][:, None] + logA
        psi[t] = cand.argmax(axis=0)
        delta[t] = cand.max(axis=0) + logB[:, seq[t]]
    path = np.zeros(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path, delta[-1].max()


# ----------------------------------------------------------------------------------------------
# Snapshot features (leakage-safe: uses only months <= t)
# ----------------------------------------------------------------------------------------------
FEATURE_COLS = [
    "recency", "never_purchased", "tenure",
    "freq_3m", "freq_6m", "freq_all", "active_months_6",
    "monetary_3m", "monetary_6m", "monetary_all", "avg_order_value",
    "visit_trend", "revenue_trend",
    "returns_3m", "returns_6m", "returns_all", "return_rate",
]


def panel_matrices(beh, ids, n_months=N_MONTHS):
    """Turn the long behavior table into (n_customers, n_months) arrays."""
    out = {}
    for col in ["visits", "revenue", "contribution", "returns", "items"]:
        pv = (beh.pivot(index="customer_id", columns="month", values=col)
                 .reindex(index=ids, columns=range(1, n_months + 1)).fillna(0.0))
        out[col] = pv.values
    return out


def build_features(M, first, ids, t):
    """Features for the snapshot at the END of month t. Only columns [:t] (months 1..t) are read.

    Customers whose first activity is after t are not yet known and are excluded.
    recency: months since last purchase; for customers with no purchase yet it is
             t - first_month + 1 (time since they first appeared) and never_purchased = 1.
    """
    V = M["visits"][:, :t]
    R = M["revenue"][:, :t]
    Rt = M["returns"][:, :t]
    elig = first <= t
    months = np.arange(1, t + 1)
    bought = V > 0
    lastm = (bought * months).max(axis=1)
    never = lastm == 0
    recency = np.where(never, t - first + 1, t - lastm)
    freq_all = V.sum(1)
    mon_all = R.sum(1)
    ret_all = Rt.sum(1)
    df = pd.DataFrame({
        "customer_id": ids, "snapshot": t,
        "recency": recency, "never_purchased": never.astype(int), "tenure": t - first,
        "freq_3m": V[:, -3:].sum(1), "freq_6m": V[:, -6:].sum(1), "freq_all": freq_all,
        "active_months_6": bought[:, -6:].sum(1),
        "monetary_3m": R[:, -3:].sum(1), "monetary_6m": R[:, -6:].sum(1), "monetary_all": mon_all,
        "avg_order_value": mon_all / np.maximum(freq_all, 1),
        "visit_trend": V[:, -3:].mean(1) - V[:, -6:-3].mean(1),
        "revenue_trend": R[:, -3:].mean(1) - R[:, -6:-3].mean(1),
        "returns_3m": Rt[:, -3:].sum(1), "returns_6m": Rt[:, -6:].sum(1), "returns_all": ret_all,
        "return_rate": ret_all / np.maximum(freq_all + ret_all, 1),
    })
    return df[elig].reset_index(drop=True)


def build_labels(M, ids, first, t):
    """Purchase = >=1 invoice in t+1. Churn = zero invoices in BOTH t+1 and t+2. (Labels only - never features.)"""
    V = M["visits"]
    elig = first <= t
    out = pd.DataFrame({
        "customer_id": ids, "snapshot": t,
        "y_purchase": (V[:, t] > 0).astype(int),
        "y_churn": ((V[:, t] == 0) & (V[:, t + 1] == 0)).astype(int),
    })
    return out[elig].reset_index(drop=True)
