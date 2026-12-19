"""Interactive 6-month paired financial simulator wrapping ir_policy.py & starter.simulate.

All financial figures are simulator-generated under the Data Dictionary assumptions
(VALUE = PKR 4,500 saved contribution, P_EVENT, EFFECT, RESP), NOT empirical causal
outcomes from the Online Retail II dataset.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import ir_policy as PL
from services.data_service import load_predictions_test
from services.policy_service import (
    allocate_q_for_costs,
    load_q_table_bundle,
    normalize_cost_vector,
)


def _run_single_policy_fast(
    policy_name: str,
    start_risk: np.ndarray,
    budget: float,
    cost_vec: np.ndarray,
    seed: int,
    Q: np.ndarray,
    n_steps: int = PL.N_STEPS,
) -> dict[str, Any]:
    """Run one 6-month paired simulation bit-for-bit identical to `ir_policy.run_policy` & `starter.simulate`.

    Uses NumPy PCG64 vectorized draws (`rng.random(n)` matches `n` sequential `rng.random()`
    calls bit-for-bit) for ~55x faster interactive response on student laptops.
    """
    rng = np.random.default_rng(int(seed))
    risk = np.asarray(start_risk, dtype=int).copy()
    n = len(risk)
    spend = 0.0
    net = 0.0
    cum_spend: list[float] = []
    cum_net: list[float] = []
    month_spend: list[float] = []
    counts = np.zeros((n_steps, 6), dtype=int)

    for m in range(n_steps):
        rem = n_steps - m
        if policy_name == "wait" or float(budget) == 0.0:
            act = np.zeros(n, dtype=int)
        elif policy_name == "sms_high_risk":
            act = np.zeros(n, dtype=int)
            sms_c = float(cost_vec[PL.SMS])
            if sms_c > 0:
                k = int(float(budget) // sms_c)
                act[np.flatnonzero(risk == 2)[:k]] = PL.SMS
        elif policy_name == "q_learning_advantage":
            act = allocate_q_for_costs(risk, rem, float(budget), cost_vec, Q, rank_by="advantage")
        else:
            act = allocate_q_for_costs(risk, rem, float(budget), cost_vec, Q, rank_by="ratio")

        s_m = float(cost_vec[act].sum())
        # Bit-for-bit vectorized equivalent of starter.simulate(risk[i], act[i], rng)
        draws = rng.random(n)
        p = PL.P_EVENT[risk]
        uplift = PL.EFFECT[act] * PL.RESP[risk]
        thresh = p * (1.0 - uplift)
        saved = (draws >= thresh) & (draws < p)
        risk = np.where(draws < thresh, 2, np.maximum(0, risk - 1))
        net += float((PL.VALUE * saved - cost_vec[act]).sum())

        spend += s_m
        month_spend.append(s_m)
        counts[m] = np.bincount(act, minlength=6)
        cum_spend.append(spend)
        cum_net.append(net)

    roi = (100.0 * net / spend) if spend > 0.0 else float("nan")
    return {
        "spend": spend,
        "net": net,
        "incremental": net + spend,
        "roi": roi,
        "cum_spend": cum_spend,
        "cum_net": cum_net,
        "month_spend": month_spend,
        "counts": counts,
        "end_high_share": float(np.mean(risk == 2)),
    }


@st.cache_data(show_spinner=False, max_entries=32)
def run_paired_scenario(
    budget: float = 500_000.0,
    cost_factor: float = 1.0,
    custom_costs_items: tuple[tuple[str, float], ...] | None = None,
    n_runs: int = 20,
    base_seed: int = 5000,
    n_steps: int = PL.N_STEPS,
) -> dict[str, Any]:
    """Execute paired 6-month simulations comparing Q-Learning, Wait, and SMS-to-High-Risk.

    Uses identical random seeds and starting risks per run for paired comparison.
    Matches `ir_policy.run_policy` bit-for-bit on standard scaled costs while
    also supporting consistent per-action custom cost vectors.
    """
    if float(budget) < 0.0:
        raise ValueError("Budget must be >= 0.")
    if int(n_runs) < 1:
        raise ValueError("Number of simulation runs must be >= 1.")

    custom_costs = dict(custom_costs_items) if custom_costs_items else None
    cost_vec, costs_modified = normalize_cost_vector(cost_factor=cost_factor, custom_costs=custom_costs)

    preds = load_predictions_test()
    p22 = preds[preds["snapshot"] == 22].sort_values("customer_id").reset_index(drop=True)
    start_risk = PL.risk_from_prob(p22["p_churn"].values)
    Q = load_q_table_bundle()["Q"]

    policies = ["q_learning", "sms_high_risk", "wait"]
    run_rows: list[dict[str, Any]] = []
    q_monthly_spend_runs: list[list[float]] = []
    q_monthly_counts_sum = np.zeros((n_steps, 6), dtype=float)

    for run_idx in range(int(n_runs)):
        seed = int(base_seed) + run_idx
        for pol_name in policies:
            res = _run_single_policy_fast(
                pol_name,
                start_risk,
                float(budget),
                cost_vec,
                seed,
                Q=Q,
                n_steps=n_steps,
            )

            run_rows.append(
                {
                    "run": run_idx,
                    "seed": seed,
                    "policy": pol_name,
                    "spend": float(res["spend"]),
                    "incremental": float(res["incremental"]),
                    "net": float(res["net"]),
                    "roi": float(res["roi"]) if not np.isnan(res["roi"]) else np.nan,
                    "end_high_share": float(res["end_high_share"]),
                }
            )
            if pol_name == "q_learning":
                q_monthly_spend_runs.append(list(res["month_spend"]))
                q_monthly_counts_sum += res["counts"]

    runs_df = pd.DataFrame(run_rows)

    # Summary by policy
    summary_rows = []
    for pol_name in policies:
        sub = runs_df[runs_df["policy"] == pol_name]
        spend_mean = float(sub["spend"].mean())
        roi_series = sub["roi"].dropna()
        summary_rows.append(
            {
                "policy": pol_name,
                "spend_mean": spend_mean,
                "spend_sd": float(sub["spend"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "incremental_mean": float(sub["incremental"].mean()),
                "incremental_sd": float(sub["incremental"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "net_mean": float(sub["net"].mean()),
                "net_sd": float(sub["net"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "net_min": float(sub["net"].min()),
                "net_max": float(sub["net"].max()),
                "roi_mean": float(roi_series.mean()) if len(roi_series) > 0 and spend_mean > 0 else np.nan,
                "roi_sd": float(roi_series.std(ddof=1)) if len(roi_series) > 1 and spend_mean > 0 else np.nan,
                "end_high_share": float(sub["end_high_share"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Paired differences (same run/seed)
    piv = runs_df.pivot(index="run", columns="policy", values="net")
    paired_rows = []
    for comp_name, other in [("q_learning - wait", "wait"), ("q_learning - sms_high_risk", "sms_high_risk")]:
        diff = piv["q_learning"] - piv[other]
        mean_d = float(diff.mean())
        sd_d = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
        half_ci = 1.96 * sd_d / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
        paired_rows.append(
            {
                "comparison": comp_name,
                "mean_diff": mean_d,
                "sd": sd_d,
                "ci95_low": mean_d - half_ci,
                "ci95_high": mean_d + half_ci,
                "runs_better": f"{int((diff > 0).sum())}/{len(diff)}",
            }
        )
    paired_df = pd.DataFrame(paired_rows)

    # Monthly spend & action counts (mean across runs for Q-learning)
    avg_monthly_spend = np.mean(q_monthly_spend_runs, axis=0)
    avg_monthly_counts = q_monthly_counts_sum / float(n_runs)
    monthly_rows = []
    for m in range(n_steps):
        sp = float(avg_monthly_spend[m])
        row = {
            "month": m + 1,
            "spend": sp,
            "budget": float(budget),
            "utilisation": (sp / float(budget)) if float(budget) > 0 else 0.0,
        }
        for a_idx, act in enumerate(PL.ACTIONS):
            row[f"n_{act}"] = float(avg_monthly_counts[m, a_idx])
        monthly_rows.append(row)
    monthly_df = pd.DataFrame(monthly_rows)

    return {
        "budget": float(budget),
        "cost_vec": cost_vec.tolist(),
        "costs_modified": costs_modified,
        "n_runs": int(n_runs),
        "n_customers": len(start_risk),
        "summary_df": summary_df,
        "paired_df": paired_df,
        "runs_df": runs_df,
        "monthly_df": monthly_df,
    }
