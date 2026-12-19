# IntelliRetain AI — Customer Retention & Decision-Support Platform

**COMSATS University Islamabad · Fifth-Semester Machine Learning Final Lab Project**

IntelliRetain AI is a full-stack Streamlit business intelligence and machine learning decision-support application built around a dark optical **Liquid Glass** interface. It integrates the existing trained ML models, PCA/K-Means segmentation, Hidden Markov Model (HMM) forward filtering, dynamic customer-level Explainable AI (SHAP & LIME), tabular Q-Learning policy, and a paired 6-month financial retention simulator.

---

## Key Features & Eight Application Views

1. **Executive Overview** — Portfolio KPIs separating historical dataset totals (`5,847` customers) from Snapshot 22 evaluated accounts (`5,435`), churn risk & segment distributions, HMM engagement mix, 24-month activity trends, Month-1 budget utilization, and 6-month simulated policy comparison.
2. **Customer Explorer** — Searchable customer ID selector, snapshot selector, multi-dimensional cohort filters, behavioral profile & HMM trajectories, 24-month activity timeline, full-population budget-constrained action recommendation, and CSV export.
3. **Data Quality & Exploratory Data** — Live dataset inventory, Notebook 01/02 cleaning reconciliation funnel (`1,067,371` raw → `785,392` sales + `17,586` returns), missing-value audit, IQR outlier audit, temporal class balance, 21×21 development correlation heatmap, and leakage-prevention forward validation design.
4. **Customer Segmentation & HMM** — PCA variance retention (`6` components, `91.6%` variance), interactive PC1/PC2 scatter, K-Means silhouette comparison (`K = 2..6`, optimal `K = 5`), business-labeled segment profiles, HMM transition (`A`) and emission (`B`) matrices, and live customer online Greedy vs. offline Viterbi comparison.
5. **Machine Learning Model Performance** — Locked test evaluation (`10,683` rows) across Logistic Regression, Decision Tree (selected), Random Forest, RBF SVM (Platt calibrated), and the separate Random Forest purchase model; includes computed F1 scores, ROC/PR/calibration curves, and an interactive exploratory threshold & asymmetric cost (`2·FP + 9·FN`) confusion matrix lab.
6. **Explainable AI** — Dynamic on-demand local **SHAP** (Permutation explainer using `data/xai_background.csv.gz`) and **LIME** (`LimeTabularExplainer` on development data) for *any* selected customer, snapshot, and model family, plus global SHAP, feature/group permutation importance, and interactive Partial Dependence (PDP + ICE IQR).
7. **Q-Learning & Retention Policy** — 3-seed training convergence curves (`100,000` episodes/seed, 6-month horizon), interactive Q-table heatmap (`remaining = 1..6`, mean/seed/exact DP optimum), 18-state regret comparison, uncapped greedy vs. ratio-ranked budgeted policy analysis, and live Bellman Q-update demonstration.
8. **Budget & Financial Simulation** — Interactive 6-month paired Monte Carlo simulator wrapping `ir_policy.py` and `starter.simulate()` with default PKR `500,000` cap, `-40%` (`PKR 300,000`) comparison, tight-cap stress (`PKR 13,000`), zero-budget guardrail, custom per-action unit costs, paired policy differences, net-benefit box plots, monthly action mix, and customer allocation CSV export.

---

## Supported Python Version & Installation (Windows)

- **Tested Environment:** Python `3.14.8` (64-bit Windows), Streamlit `1.68.0`, scikit-learn `1.9.1`.
- **Note on Virtual Environments:** Keep `.venv/` excluded from final submission archives (listed in `.gitignore`).

### 1. Create and Activate a Virtual Environment

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Tested Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Launch the Application

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`) in a Chromium browser (Chrome, Edge, Brave, Arc) for full SVG optical refraction, or Safari/Firefox for automatic frosted Liquid Glass fallback.

### 4. Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io/) and click **Create app** → **Yup, I have an app**.
2. Select repository: `daud-hayat-8183/IntelliRetain-AI`, branch: `main`, main file path: `app.py`.
3. Under **Advanced settings**, select **Python 3.12** or **Python 3.13** (compatible with all pinned packages in `requirements.txt`).
4. Click **Deploy** — no secrets or external API keys are required.

---

## Project Folder Structure

```text
IntelliRetain/
├── app.py                              # Main Streamlit entrypoint (st.navigation across all 8 views)
├── .streamlit/config.toml              # Dark Liquid Glass native Streamlit theme & chart palettes
├── assets/
│   ├── css/                            # Modular tokens, ambient background, 5 glass variants, components, responsive
│   └── js/                             # Singleton Canvas particle network + LERP cursor-responsive optical glass
├── frontend/
│   ├── theme.py                        # CSS/JS loader + pure-Python Display-P3-safe PNG refraction baker
│   ├── charts.py                       # Unified transparent Apache ECharts 6.1 chart builders
│   ├── components.py                   # Shared KPI grids, headers, meters, badges, callouts
│   └── views/                          # All 8 application pages
├── services/
│   ├── data_service.py                 # Cached data/table loading, deduplicated snapshot joins, customer timelines
│   ├── model_service.py                # Model deserialization, F1, threshold cost lab, ROC/PR/calibration, PCA
│   ├── explainability_service.py       # Dynamic per-customer SHAP & LIME + PDP/ICE
│   ├── policy_service.py               # Q-table inspection, Bellman demo, full-population budget allocation
│   └── financial_service.py            # Paired 6-month Monte Carlo financial simulator
├── tests/
│   ├── test_backend_services.py        # ML reproducibility, joins, F1, XAI, budget & simulator invariant tests
│   └── test_streamlit_app.py           # Streamlit AppTest suite for app.py and all 8 views
├── data/                               # Adapted Online Retail II datasets & saved predictions/allocations
├── models/                             # Saved trained joblib models & frozen JSON configurations
├── tables/                             # Saved evaluation, audit, XAI, Q-learning, and financial tables
├── figures/                            # Reference notebook figures
├── ir_utils.py / ir_models.py / ir_policy.py / starter.py   # Original preserved backend modules
├── requirements.txt
└── README.md
```

---

## How Existing Models & Financial Simulator Work

- **Model Loading:** `services/model_service.py` imports `ir_utils` and `ir_models` before deserializing `.joblib` artifacts via `@st.cache_resource`. Raw features are supplied in the exact order defined in `models/model_feature_cols.json` directly into each saved `Pipeline` / `CalibratedSVM` so preprocessing (`signed_log1p` → `StandardScaler`) is never applied twice. Reproducibility against `data/predictions_test.csv.gz` is verified to `< 1e-12` max absolute difference.
- **Financial Simulator:** `services/financial_service.py` runs paired 6-month rollouts over all `5,435` Snapshot 22 customers using identical RNG draws per customer per month (including `wait`) across `q_learning`, `sms_high_risk`, and `wait`. The monthly budget resets each month, enforces at most one affordable action per customer, and returns `ROI = N/A` whenever spending is zero. When individual action costs are edited, Q-values are updated via the documented immediate-reward approximation (`Q_adj(s, a) = Q(s, a) + BASE_COST[a] − new_cost[a]`) rather than silently claiming the Q-table was retrained.

---

## Running Automated Tests

```powershell
python -m pytest -v tests/
```

---

## Known Limitations & Academic Confirmation Items

1. **Adapted Dataset Substitution (Instructor Confirmation Required):** The backend uses the adapted **UCI Online Retail II** dataset (Dec 2009 – Nov 2011) instead of the synthetic dataset described in the original starter guide. Consequently, `interventions.csv` and `complaints.csv` are absent, and `starter.load()` intentionally fails validation (preserved unmodified). Return/cancellation events (`returns.csv`) are used as behavioral complaint proxies, and gross contribution assumes `MARGIN = 0.40`.
2. **Simulated Financial Outcomes & Currency Separation:** Historical spending in the Online Retail II dataset is in **GBP**, whereas retention budgets (`PKR 500,000`), intervention unit costs (`[0, 10, 25, 500, 750, 1000]` PKR), and saved event contribution (`PKR 4,500`) are **simulator-generated PKR figures** under Data Dictionary assumptions—not empirical causal outcomes.
3. **Non-Binding Standard Budget Cap:** Under the base (`PKR 500,000`) and `-40%` (`PKR 300,000`) monthly caps, ratio-ranked Q-Learning spends ~`PKR 50,130` in Month 1 (~`PKR 232k` over 6 months), so both caps yield identical Q-Learning allocations; SMS-to-High-Risk yields higher total 6-month net benefit while Q-Learning achieves higher ROI (`~894%` vs `~778%`). Under a binding tight cap (`PKR 13,000`), Q-Learning beats SMS on both net benefit (`20/20` paired runs) and ROI.
4. **Navigation Alignment Check:** All eight core analytical views are implemented under `app.py` (`st.navigation`); confirm final view titles against the instructor's original starter guide rubric if exact naming is checked.
5. **Scikit-learn Version Note:** Models were originally pickled in `scikit-learn 1.6.1` and verified under `1.9.1` with `< 1e-12` prediction difference across all `10,683` locked test records.
