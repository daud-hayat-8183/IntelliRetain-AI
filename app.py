"""IntelliRetain AI — Main Streamlit Application Entrypoint.

Run locally on Windows with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from frontend.components import render_sidebar_brand
from frontend.theme import mount_liquid_glass_system

st.set_page_config(
    page_title="IntelliRetain AI — Customer Retention Intelligence",
    page_icon=":material/water_drop:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize shared cross-page session state once
if "selected_customer_id" not in st.session_state:
    st.session_state.selected_customer_id = 15098
if "selected_snapshot" not in st.session_state:
    st.session_state.selected_snapshot = 22
if "active_budget_pkr" not in st.session_state:
    st.session_state.active_budget_pkr = 500_000
if "active_cost_factor" not in st.session_state:
    st.session_state.active_cost_factor = 1.0
if "reduced_effects" not in st.session_state:
    st.session_state.reduced_effects = False

# Single coherent Streamlit navigation across all 8 required views
pages = {
    "Decision Intelligence": [
        st.Page(
            "frontend/views/executive_overview.py",
            title="Executive Overview",
            icon=":material/dashboard:",
            url_path="executive-overview",
            default=True,
            help="Portfolio KPIs, risk & segment distributions, monthly trends, and simulated retention policy outcomes.",
        ),
        st.Page(
            "frontend/views/customer_explorer.py",
            title="Customer Explorer",
            icon=":material/person_search:",
            url_path="customer-explorer",
            help="Search and filter customers, inspect 24-month behavioral timelines, HMM trajectories, and budget-constrained actions.",
        ),
    ],
    "Analytics & Modeling": [
        st.Page(
            "frontend/views/data_quality.py",
            title="Data Quality & EDA",
            icon=":material/fact_check:",
            url_path="data-quality",
            help="Dataset inventory, cleaning reconciliation, missingness, IQR outliers, correlations, and leakage prevention audit.",
        ),
        st.Page(
            "frontend/views/segmentation_hmm.py",
            title="Segmentation & HMM",
            icon=":material/hub:",
            url_path="segmentation-hmm",
            help="PCA variance retention, K-Means silhouette selection (K=2..6), business segment profiles, and forward-filtered HMM analysis.",
        ),
        st.Page(
            "frontend/views/model_performance.py",
            title="Model Performance",
            icon=":material/model_training:",
            url_path="model-performance",
            help="Compare four churn models and the purchase model with ROC/PR curves, calibration, F1, and interactive cost thresholds.",
        ),
        st.Page(
            "frontend/views/explainable_ai.py",
            title="Explainable AI",
            icon=":material/psychology:",
            url_path="explainable-ai",
            help="Dynamic per-customer local SHAP and LIME explanations, global feature importance, permutation importance, and PDP/ICE.",
        ),
    ],
    "Policy & Financials": [
        st.Page(
            "frontend/views/q_learning_policy.py",
            title="Q-Learning & Policy",
            icon=":material/route:",
            url_path="q-learning-policy",
            help="Inspect Q-learning training curves, 3-seed Q-table heatmaps, exact-optimum regret, and live Bellman updates.",
        ),
        st.Page(
            "frontend/views/budget_simulator.py",
            title="Budget & Financials",
            icon=":material/account_balance_wallet:",
            url_path="budget-simulator",
            help="Interactive 6-month paired financial simulator with budget caps, custom intervention costs, box plots, and CSV export.",
        ),
    ],
}

active_page = st.navigation(pages, position="sidebar")

with st.sidebar:
    render_sidebar_brand()
    st.space("small")
    st.caption("Global scenario & accessibility")
    budget_preset = st.segmented_control(
        "Active monthly budget",
        options=["500k", "300k (-40%)", "13k Stress"],
        default=(
            "500k"
            if st.session_state.active_budget_pkr == 500_000
            else ("300k (-40%)" if st.session_state.active_budget_pkr == 300_000 else "13k Stress")
        ),
        help="Applies the active monthly retention cap across Executive Overview and Customer Explorer.",
    )
    if budget_preset == "500k":
        st.session_state.active_budget_pkr = 500_000
    elif budget_preset == "300k (-40%)":
        st.session_state.active_budget_pkr = 300_000
    elif budget_preset == "13k Stress":
        st.session_state.active_budget_pkr = 13_000

    reduced = st.toggle(
        "Reduced visual effects",
        value=st.session_state.reduced_effects,
        help="Disables canvas particles and heavy optical blur for lower-power laptops or motion sensitivity.",
    )
    st.session_state.reduced_effects = reduced
    st.caption(
        "Backend: Online Retail II (adapted) · Snapshot 22 (Sep 2011) · "
        "Financials in PKR are simulator outputs."
    )

# Mount Dark Liquid Glass CSS + singleton particle canvas + cursor-responsive reflections
mount_liquid_glass_system(reduced_effects=st.session_state.reduced_effects)

active_page.run()
