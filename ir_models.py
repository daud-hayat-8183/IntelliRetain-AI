"""IntelliRetain AI - model helpers (notebook 05 onwards, and the Streamlit app).

Keep this file next to ir_utils.py. Classes live here (not in a notebook) so saved models
can be loaded by the app and by the scoring script.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import ir_utils as U

# ----------------------------------------------------------------------------------------------
# Forward-validation design (dev snapshots 6-18; a label at t needs months t+1, t+2)
# ----------------------------------------------------------------------------------------------
LABEL_GAP = 2            # train snapshots must satisfy t <= first_eval_snapshot - LABEL_GAP
OUTER_FOLDS = [          # (train snapshots) -> (evaluation snapshots)
    dict(name="outer1", train=(6, 10), eval=(13, 14)),
    dict(name="outer2", train=(6, 12), eval=(15, 16)),
    dict(name="outer3", train=(6, 14), eval=(17, 18)),
]


def inner_folds(train_hi, lo=6, min_train_snaps=2):
    """Forward folds INSIDE an outer training window. Validation = 2 snapshots; training ends
    LABEL_GAP before the validation window starts, so no label overlaps the validation period."""
    folds = []
    for k in range(2):
        v_hi = train_hi - 2 * k
        v_lo = v_hi - 1
        tr_hi = v_lo - LABEL_GAP
        if tr_hi - lo + 1 >= min_train_snaps:
            folds.append(dict(train=(lo, tr_hi), val=(v_lo, v_hi)))
    return folds


def rows_between(df, rng):
    return df[df.snapshot.between(rng[0], rng[1])]


def check_no_overlap():
    """Assertion used in the notebook: every outer/inner fold respects the label gap."""
    for o in OUTER_FOLDS:
        assert o["train"][1] <= o["eval"][0] - LABEL_GAP, o
        assert o["eval"][1] <= U.DEV[1], o
        for f in inner_folds(o["train"][1]):
            assert f["train"][1] <= f["val"][0] - LABEL_GAP, f
            assert f["val"][1] <= o["train"][1], f
    return True


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
def make_pipe(est):
    """signed-log -> standardise -> estimator (same preprocessing as the segmentation notebook)."""
    return Pipeline([("log", FunctionTransformer(U.signed_log1p)),
                     ("scale", StandardScaler()),
                     ("clf", est)])


class CalibratedSVM(BaseEstimator, ClassifierMixin):
    """RBF SVM + Platt scaling fitted on the LAST two snapshots of the training window.

    * The SVM is trained on snapshots <= T-3 (a random, seeded subsample of at most `max_rows`
      rows, because an RBF SVM is O(n^2)); the sigmoid is fitted on snapshots T-1..T, which the
      SVM never saw -> calibration uses held-out, later data (no look-ahead).
    * `predict_proba` returns calibrated probabilities; `raw_proba` is the naive sigmoid of the
      decision score (shown in the notebook as the 'uncalibrated' comparison).
    """

    def __init__(self, C=1.0, gamma="scale", max_rows=5000, seed=42):
        self.C, self.gamma, self.max_rows, self.seed = C, gamma, max_rows, seed

    def fit(self, X, y, snapshot):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y).astype(int)
        s = np.asarray(snapshot)
        T = s.max()
        fit_m, cal_m = s <= T - 3, s >= T - 1
        if fit_m.sum() < 200 or cal_m.sum() < 200:           # tiny windows: fall back to a random split
            rng = np.random.default_rng(self.seed)
            cal_m = rng.random(len(s)) < 0.3
            fit_m = ~cal_m
        idx = np.flatnonzero(fit_m)
        if len(idx) > self.max_rows:
            idx = np.random.default_rng(self.seed).choice(idx, self.max_rows, replace=False)
        self.pipe_ = make_pipe(SVC(kernel="rbf", C=self.C, gamma=self.gamma, random_state=self.seed))
        self.pipe_.fit(X.iloc[idx], y[idx])
        score = self.pipe_.decision_function(X[cal_m]).reshape(-1, 1)
        self.platt_ = LogisticRegression(C=1e6, max_iter=1000).fit(score, y[cal_m])
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        return self.pipe_.decision_function(X)

    def predict_proba(self, X):
        p = self.platt_.predict_proba(self.decision_function(X).reshape(-1, 1))[:, 1]
        return np.c_[1 - p, p]

    def raw_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.c_[1 - p, p]


FAMILIES = ["logistic_regression", "decision_tree", "random_forest", "rbf_svm"]

GRIDS = {
    "logistic_regression": [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)],
    "decision_tree": [dict(max_depth=d, min_samples_leaf=m) for d in (3, 5, 8) for m in (50, 200)],
    "random_forest": [dict(max_depth=d, min_samples_leaf=m) for d in (6, 12) for m in (20, 100)],
    "rbf_svm": [dict(C=c, gamma=g) for c in (0.5, 2.0) for g in ("scale", 0.02)],
}


def build(family, params, seed=42):
    if family == "logistic_regression":
        return make_pipe(LogisticRegression(max_iter=3000, random_state=seed, **params))
    if family == "decision_tree":
        return make_pipe(DecisionTreeClassifier(random_state=seed, **params))
    if family == "random_forest":
        return make_pipe(RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=seed, **params))
    if family == "rbf_svm":
        return CalibratedSVM(seed=seed, **params)
    raise ValueError(family)


def fit_model(family, params, df, feats, target, seed=42):
    m = build(family, params, seed)
    if family == "rbf_svm":
        m.fit(df[feats], df[target].values, df.snapshot.values)
    else:
        m.fit(df[feats], df[target].values)
    return m


def predict(model, df, feats):
    return model.predict_proba(df[feats])[:, 1]


def tune(family, df, feats, target, train_rng, seed=42):
    """Pick hyper-parameters by mean log-loss over the inner forward folds of `train_rng`.
    Returns (best_params, inner_out_of_fold_predictions, score_table)."""
    folds = inner_folds(train_rng[1], lo=train_rng[0])
    rows, oof_by_params = [], {}
    for pi, params in enumerate(GRIDS[family]):
        losses, oofs = [], []
        for f in folds:
            tr, va = rows_between(df, f["train"]), rows_between(df, f["val"])
            m = fit_model(family, params, tr, feats, target, seed)
            p = np.clip(predict(m, va, feats), 1e-6, 1 - 1e-6)
            losses.append(log_loss(va[target], p))
            oofs.append(pd.DataFrame({"snapshot": va.snapshot.values, "y": va[target].values, "p": p}))
        rows.append(dict(family=family, params=str(params), inner_logloss=float(np.mean(losses))))
        oof_by_params[pi] = pd.concat(oofs, ignore_index=True)
    table = pd.DataFrame(rows)
    best = int(table.inner_logloss.idxmin())
    return GRIDS[family][best], oof_by_params[best], table


# ----------------------------------------------------------------------------------------------
# Metrics and cost-based thresholds
# ----------------------------------------------------------------------------------------------
def expected_cost(y, p, thr, c_fp, c_fn):
    flag = np.asarray(p) >= thr
    y = np.asarray(y).astype(bool)
    fp, fn = int((flag & ~y).sum()), int((~flag & y).sum())
    return c_fp * fp + c_fn * fn


def best_threshold(y, p, c_fp, c_fn, grid=None):
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    costs = np.array([expected_cost(y, p, t, c_fp, c_fn) for t in grid])
    return float(grid[costs.argmin()]), costs


def breakeven_threshold(c_fp, c_fn):
    """If probabilities are calibrated, flagging is worth it when p * c_fn > (1-p) * c_fp."""
    return c_fp / (c_fp + c_fn)


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[-1] += 1e-9
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def metrics(y, p, thr=None, c_fp=2, c_fn=9):
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    out = dict(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
               brier=brier_score_loss(y, p), logloss=log_loss(y, p), ece=ece(y, p),
               base_rate=float(y.mean()), n=len(y))
    if thr is not None:
        flag = p >= thr
        tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
        fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
        out.update(threshold=thr, tp=tp, fp=fp, fn=fn, tn=tn,
                   precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                   cost=c_fp * fp + c_fn * fn, cost_per_customer=(c_fp * fp + c_fn * fn) / len(y))
    return out
