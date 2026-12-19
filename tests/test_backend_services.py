"""Automated backend integration, ML reproducibility, XAI, and financial invariant tests."""

from __future__ import annotations

import math
import numpy as np
import pytest

import ir_policy as PL
import ir_utils as U
from services import (
    data_service as DS,
    explainability_service as XS,
    financial_service as FS,
    model_service as MS,
    policy_service as PS,
)


def test_snapshot_join_uniqueness_and_counts():
    customers = DS.load_customers()
    assert len(customers) == 5847
    assert customers["customer_id"].is_unique

    snap22 = DS.load_snapshot_view(22)
    assert len(snap22) == 5435
    assert snap22["customer_id"].is_unique
    assert snap22["p_churn"].between(0.0, 1.0).all()
    assert snap22["p_purchase"].between(0.0, 1.0).all()


def test_saved_models_reproduce_locked_test_predictions():
    preds = MS.get_all_churn_test_predictions()
    assert len(preds) == 10683
    max_churn_diff = float(np.max(np.abs(preds["p_decision_tree"] - preds["p_selected_saved"])))
    assert max_churn_diff < 1e-12

    snaps = DS.load_snapshots_final()
    test_snaps = snaps[snaps["split"] == "test"].merge(
        DS.load_predictions_test()[["customer_id", "snapshot", "p_purchase"]],
        on=["customer_id", "snapshot"],
        how="inner",
    )
    feats = MS.load_model_feature_cols()
    purch_model = MS.load_purchase_model()
    p_purch = purch_model.predict_proba(test_snaps[feats])[:, 1]
    assert float(np.max(np.abs(p_purch - test_snaps["p_purchase"].values))) < 1e-12


def test_segmentation_matches_saved_assignments():
    seg = MS.load_segmentation_bundle()
    snaps = DS.load_snapshots_final()
    test_df = snaps[snaps["split"] == "test"]
    X = seg["scaler"].transform(U.signed_log1p(test_df[seg["features"]].values))
    Z = seg["pca"].transform(X)
    cl = seg["kmeans"].predict(Z)
    assert np.array_equal(cl, test_df["segment"].values)
    assert seg["pca"].n_components_ == 6
    assert seg["pca"].explained_variance_ratio_.sum() > 0.90


def test_customer_timeline_and_hmm_probabilities():
    tl = DS.get_customer_timeline(15098)
    assert tl["found"] is True
    assert tl["customer_id"] == 15098
    beh = tl["behavior"]
    active = beh[beh["inferred_state"] != "not_yet_active"]
    assert len(active) > 0
    row_sums = active["p_engaged"] + active["p_neutral"] + active["p_at_risk"]
    assert np.allclose(row_sums.values, 1.0, atol=1e-6)


def test_f1_and_dynamic_threshold_cost_calculation():
    assert MS.compute_f1(0.0, 0.0) == 0.0
    assert math.isclose(MS.compute_f1(0.8, 0.5), 2 * 0.8 * 0.5 / 1.3, rel_tol=1e-9)

    preds = MS.get_all_churn_test_predictions()
    saved = MS.get_churn_test_results_enriched()
    row_010 = saved[(saved["family"] == "decision_tree") & (saved["threshold_rule"] == "cost-optimal (frozen)")].iloc[0]
    ev_010 = MS.evaluate_threshold(preds["y_churn"].values, preds["p_decision_tree"].values, 0.10, c_fp=2, c_fn=9)
    assert ev_010["tp"] == int(row_010["tp"])
    assert ev_010["fp"] == int(row_010["fp"])
    assert ev_010["fn"] == int(row_010["fn"])
    assert ev_010["tn"] == int(row_010["tn"])
    assert ev_010["cost"] == 2 * ev_010["fp"] + 9 * ev_010["fn"] == int(row_010["cost"])

    ev_050 = MS.evaluate_threshold(preds["y_churn"].values, preds["p_decision_tree"].values, 0.50, c_fp=2, c_fn=9)
    assert ev_050["cost"] != ev_010["cost"]


def test_dynamic_shap_and_lime_for_non_example_customer():
    snap22 = DS.load_snapshot_view(22)
    other_cid = int(snap22[snap22["customer_id"] != 15098].iloc[5]["customer_id"])
    exp = XS.explain_customer(other_cid, snapshot=22, model_family="decision_tree")
    assert exp["customer_id"] == other_cid
    assert exp["additivity_error"] < 0.03
    assert len(exp["comparison"]) == 21
    assert np.isfinite(exp["lime_local_pred"])


def test_budget_allocation_invariants_and_custom_costs():
    # Negative budget rejected
    with pytest.raises(ValueError):
        PS.allocate_population_month1(budget=-100.0)

    # Zero budget -> 100% wait, zero spend
    alloc0 = PS.allocate_population_month1(budget=0.0)
    assert (alloc0["action"] == "wait").all()
    assert float(alloc0["cost"].sum()) == 0.0

    # 500k and 300k (-40%) match when cap is non-binding, spend <= cap
    alloc500 = PS.allocate_population_month1(budget=500_000.0)
    alloc300 = PS.allocate_population_month1(budget=300_000.0)
    assert np.array_equal(alloc500["action"].values, alloc300["action"].values)
    assert float(alloc500["cost"].sum()) <= 500_000.0
    assert float(alloc300["cost"].sum()) <= 300_000.0

    # Tight budget binds strictly and alters allocations
    alloc13 = PS.allocate_population_month1(budget=13_000.0)
    assert float(alloc13["cost"].sum()) <= 13_000.0
    assert not np.array_equal(alloc13["action"].values, alloc500["action"].values)

    # Custom costs applied consistently
    custom = {a: float(c) for a, c in zip(PL.ACTIONS, PL.COST)}
    custom["email"] = 80.0
    alloc_custom = PS.allocate_population_month1(budget=50_000.0, custom_costs=custom)
    assert float(alloc_custom["cost"].sum()) <= 50_000.0
    email_rows = alloc_custom[alloc_custom["action"] == "email"]
    if len(email_rows) > 0:
        assert np.allclose(email_rows["cost"].values, 80.0)


def test_financial_simulator_wait_roi_and_budget_enforcement():
    # Verify bit-for-bit parity with original ir_policy.run_policy
    preds = DS.load_predictions_test()
    p22 = preds[preds["snapshot"] == 22].sort_values("customer_id").reset_index(drop=True)
    start_risk = PL.risk_from_prob(p22["p_churn"].values)
    Q = PS.load_q_table_bundle()["Q"]
    ref = PL.run_policy(PL.POLICIES["q_learning"], start_risk, 500_000.0, 1.0, 5000, Q=Q)
    fast = FS._run_single_policy_fast("q_learning", start_risk, 500_000.0, PL.COST, 5000, Q=Q)
    assert math.isclose(fast["net"], ref["net"], abs_tol=1e-9)
    assert math.isclose(fast["spend"], ref["spend"], abs_tol=1e-9)

    sim = FS.run_paired_scenario(budget=13_000.0, n_runs=3, base_seed=5000)
    wait_row = sim["summary_df"][sim["summary_df"]["policy"] == "wait"].iloc[0]
    assert math.isnan(wait_row["roi_mean"])
    assert DS.format_roi(wait_row["roi_mean"]) == "N/A"
    assert (sim["monthly_df"]["spend"] <= 13_000.0 + 1e-6).all()

    sim_zero = FS.run_paired_scenario(budget=0.0, n_runs=2, base_seed=5000)
    for _, row in sim_zero["summary_df"].iterrows():
        assert row["spend_mean"] == 0.0
        assert math.isnan(row["roi_mean"])
