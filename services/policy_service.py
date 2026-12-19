"""Q-Learning policy, Bellman step demonstration, and budget-constrained allocation service.

Wraps `models/q_table.joblib`, `models/policy_config.json`, and `ir_policy.py`
while supporting consistent individual action cost overrides (clearly flagged as
immediate-reward Q-value approximations rather than retrained Q-tables).
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import ir_policy as PL
from services.data_service import (
    MODELS_DIR,
    SEGMENT_LABELS,
    load_predictions_test,
    load_table,
)


@st.cache_resource(show_spinner=False)
def load_q_table_bundle() -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODELS_DIR / "q_table.joblib")


@st.cache_data(show_spinner=False)
def load_policy_config() -> dict[str, Any]:
    return json.loads((MODELS_DIR / "policy_config.json").read_text(encoding="utf-8"))


def normalize_cost_vector(
    cost_factor: float = 1.0,
    custom_costs: dict[str, float] | None = None,
) -> tuple[np.ndarray, bool]:
    """Return length-6 action cost vector and whether it deviates from base costs."""
    base = PL.COST.astype(float).copy()
    if custom_costs is None:
        cf = max(0.0, float(cost_factor))
        vec = base * cf
        vec[0] = 0.0
        return vec, not np.isclose(cf, 1.0)

    vec = base.copy()
    for idx, act in enumerate(PL.ACTIONS):
        if idx == 0:
            vec[0] = 0.0
        elif act in custom_costs:
            val = float(custom_costs[act])
            if val < 0.0 or np.isnan(val):
                raise ValueError(f"Action '{act}' cost must be non-negative.")
            vec[idx] = val
    modified = not np.allclose(vec, base)
    return vec, modified


def advantage_for_costs(
    Q: np.ndarray,
    rem: int,
    cost_vec: np.ndarray,
) -> np.ndarray:
    """Q advantage over waiting under a specific action cost vector, shape (3, 6).

    Matches `ir_policy.advantage`: cost enters Q through immediate reward, so
    changing cost from BASE_COST[a] to cost_vec[a] shifts Q(s, a) by
    (BASE_COST[a] - cost_vec[a]) while holding the continuation policy fixed.
    """
    cost_delta = PL.COST - np.asarray(cost_vec, dtype=float)
    adv = Q[:, int(rem), :] - Q[:, int(rem), [0]] + cost_delta
    adv[:, 0] = 0.0
    return adv


def candidate_pairs_for_costs(
    Q: np.ndarray,
    rem: int,
    cost_vec: np.ndarray,
    rank_by: str = "ratio",
) -> list[tuple[float, int, int, float, float]]:
    """Return sorted (score, risk_id, action_id, unit_cost, advantage_pkr) for positive-advantage actions."""
    adv = advantage_for_costs(Q, rem, cost_vec)
    pairs: list[tuple[float, int, int, float, float]] = []
    for g in range(3):
        for a in range(1, 6):
            c = float(cost_vec[a])
            adv_val = float(adv[g, a])
            if adv_val > 0.0 and c > 0.0:
                score = adv_val / c if rank_by == "ratio" else adv_val
                pairs.append((score, g, a, c, adv_val))
            elif adv_val > 0.0 and c == 0.0:
                # Free positive-advantage action (if user explicitly sets cost to 0)
                score = float("inf") if rank_by == "ratio" else adv_val
                pairs.append((score, g, a, 0.0, adv_val))
    pairs.sort(key=lambda x: (-x[0], -x[4]))
    return pairs


def allocate_q_for_costs(
    risk: np.ndarray,
    rem: int,
    budget: float,
    cost_vec: np.ndarray,
    Q: np.ndarray,
    rank_by: str = "ratio",
) -> np.ndarray:
    """Budgeted greedy allocation matching `ir_policy.allocate_q` for any valid cost vector.

    Guarantees:
    - budget <= 0 -> all customers receive Wait (0) unless an action is free.
    - At most one affordable intervention per customer.
    - Total spend <= budget strictly.
    - Matches `ir_policy.allocate_q` bit-for-bit when cost_vec == COST * cf.
    """
    risk_arr = np.asarray(risk, dtype=int)
    act = np.zeros(len(risk_arr), dtype=int)
    if float(budget) < 0.0:
        raise ValueError("Budget must be non-negative.")

    free = np.ones(len(risk_arr), dtype=bool)
    remaining = float(budget)

    for _, g, a, c, _ in candidate_pairs_for_costs(Q, rem, cost_vec, rank_by=rank_by):
        if c == 0.0:
            if float(budget) == 0.0:
                # Zero-budget invariant: do not allocate paid interventions; wait on zero budget
                continue
            idx = np.flatnonzero(free & (risk_arr == g))
        else:
            k = int(remaining // c)
            if k <= 0:
                continue
            idx = np.flatnonzero(free & (risk_arr == g))[:k]
        if len(idx) == 0:
            continue
        act[idx] = a
        free[idx] = False
        remaining -= len(idx) * c
    return act


def allocate_population_month1(
    budget: float = 500_000.0,
    cost_factor: float = 1.0,
    custom_costs: dict[str, float] | None = None,
    policy_name: str = "q_learning",
    rem: int = PL.N_STEPS,
) -> pd.DataFrame:
    """Run full-population month-1 allocation for all 5,435 snapshot-22 customers."""
    if float(budget) < 0.0:
        raise ValueError("Monthly budget cannot be negative.")

    q_bundle = load_q_table_bundle()
    Q = q_bundle["Q"]
    cost_vec, _ = normalize_cost_vector(cost_factor=cost_factor, custom_costs=custom_costs)

    preds = load_predictions_test()
    p22 = preds[preds["snapshot"] == 22].sort_values("customer_id").reset_index(drop=True)
    risk = PL.risk_from_prob(p22["p_churn"].values)

    if policy_name == "wait" or float(budget) == 0.0:
        act_ids = np.zeros(len(risk), dtype=int)
    elif policy_name == "sms_high_risk":
        act_ids = np.zeros(len(risk), dtype=int)
        sms_cost = float(cost_vec[PL.SMS])
        if sms_cost > 0:
            k = int(float(budget) // sms_cost)
            act_ids[np.flatnonzero(risk == 2)[:k]] = PL.SMS
    elif policy_name == "q_learning_advantage":
        act_ids = allocate_q_for_costs(risk, rem, float(budget), cost_vec, Q, rank_by="advantage")
    else:
        act_ids = allocate_q_for_costs(risk, rem, float(budget), cost_vec, Q, rank_by="ratio")

    adv_mat = advantage_for_costs(Q, rem, cost_vec)
    gross = PL.one_step_gross(risk, act_ids)
    costs = cost_vec[act_ids]
    q_adv = np.array([adv_mat[int(r), int(a)] for r, a in zip(risk, act_ids)], dtype=float)

    out = pd.DataFrame(
        {
            "customer_id": p22["customer_id"].values,
            "segment": p22["segment"].values,
            "segment_name": p22["segment_name"].values,
            "segment_label": p22["segment"].map(SEGMENT_LABELS).values,
            "hmm_state": p22["hmm_state"].values,
            "p_churn": p22["p_churn"].values,
            "p_purchase": p22["p_purchase"].values,
            "risk_id": risk,
            "risk": [PL.RISK_NAMES[int(r)] for r in risk],
            "action_id": act_ids,
            "action": [PL.ACTIONS[int(a)] for a in act_ids],
            "cost": costs,
            "exp_incremental_contribution_1step": gross,
            "exp_net_1step": gross - costs,
            "q_advantage": q_adv,
        }
    )
    return out


def get_q_heatmap_df(remaining: int = 6, source: str = "mean") -> pd.DataFrame:
    """Return 3x6 Q-value table (rows=risk, cols=actions) for a given remaining horizon."""
    bundle = load_q_table_bundle()
    if source == "exact_optimum":
        q_mat = bundle["Q_true"][:, int(remaining), :]
    elif source.startswith("seed_"):
        seed_id = int(source.split("_")[1])
        q_mat = bundle["Q_seeds"][seed_id][:, int(remaining), :]
    else:
        q_mat = bundle["Q"][:, int(remaining), :]
    return pd.DataFrame(q_mat, index=[r.title() for r in PL.RISK_NAMES], columns=PL.ACTIONS)


def demonstrate_manual_q_update(
    risk_id: int = 2,
    remaining: int = 3,
    action_id: int = 3,
    visit_n: int = 500,
    seed: int = 7,
) -> dict[str, Any]:
    """Reproduce Notebook 07 Cell 14 single Bellman Q-learning update step."""
    from starter import simulate

    bundle = load_q_table_bundle()
    Q = bundle["Q"]
    gamma = float(bundle["gamma"])
    alpha0, alpha_n0, alpha_min = bundle["alpha_schedule"]
    alpha = max(float(alpha_min), float(alpha0) / (1.0 + float(visit_n) / float(alpha_n0)))

    rng = np.random.default_rng(int(seed))
    next_risk, reward = simulate(int(risk_id), int(action_id), rng)
    q_old = float(Q[int(risk_id), int(remaining), int(action_id)])
    best_next = float(Q[int(next_risk), int(remaining) - 1].max()) if int(remaining) > 1 else 0.0
    target = float(reward) + gamma * best_next
    td_error = target - q_old
    q_new = q_old + alpha * td_error

    return {
        "risk_name": PL.RISK_NAMES[int(risk_id)],
        "remaining": int(remaining),
        "action_name": PL.ACTIONS[int(action_id)],
        "action_cost": float(PL.COST[int(action_id)]),
        "next_risk_name": PL.RISK_NAMES[int(next_risk)],
        "reward": float(reward),
        "saved_event": bool(reward + PL.COST[int(action_id)] > 0),
        "visit_n": int(visit_n),
        "gamma": gamma,
        "alpha": alpha,
        "q_old": q_old,
        "best_next": best_next,
        "target": target,
        "td_error": td_error,
        "q_new": q_new,
    }


def get_seed_agreement_summary() -> pd.DataFrame:
    """Return learned vs exact optimum policy table from tables/q_policy.csv."""
    return load_table("q_policy").copy()
