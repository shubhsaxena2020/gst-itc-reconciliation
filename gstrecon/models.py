"""Candidate pair scorers for the end-to-end comparison (scripts/e2e.py) and the exported model.

Every family is wrapped in `Scorer`, a PairScorer with the same fit/predict interface, so the rest of the pipeline
(assignment, calibration, certification, the reconcile tool) is unchanged. Optional libraries (LightGBM, XGBoost,
CatBoost) are imported only when their family is used, so the core package does not depend on them.
"""
from __future__ import annotations

import numpy as np

from .matchers import PairScorer

FAMILIES = ["hgb", "lgbm", "xgb", "cat", "lr", "mlp"]
HGB_CURRENT = dict(learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, min_samples_leaf=20)
# Monotone constraints on the obvious features (hgb50 study, 28 Nov 2026): agreement on an identity field can only raise
# the match probability (+1); a larger identity or amount mismatch can only lower it (-1). Dates, context counts and
# ranks stay free (0): late booking and day/month swaps make date distance non-monotone.
MONO_UP = ["gstin_eq", "gstin_fixed_eq", "pan_eq", "inv_raw_eq", "inv_norm_eq", "inv_digits_eq", "inv_sim", "inv_jw",
           "rate_eq", "tax_type_eq", "doc_eq", "sign_eq"]
MONO_DOWN = ["gstin_ham", "inv_lev", "inv_num_logdiff", "taxable_absdiff_log", "taxable_reldiff", "itc_absdiff_log",
             "total_reldiff"]


def monotone_cst(features: list[str]) -> list[int]:
    return [1 if f in MONO_UP else -1 if f in MONO_DOWN else 0 for f in features]


def make_clf(family: str, params: dict, seed: int):
    p = dict(params)
    if family == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=400, early_stopping=True, validation_fraction=0.15,
                                              random_state=seed, **p)
    if family == "hgb_wide":  # HGB with its early-stopping, depth and feature-bagging settings also tuned (hgb_v2 study)
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(early_stopping=True, random_state=seed, **p)
    if family == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, **p)
    if family == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed, n_jobs=1, tree_method="hist", eval_metric="logloss", **p)
    if family == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False, **p)
    if family == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **p))
    if family == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        p["hidden_layer_sizes"] = tuple(int(x) for x in str(p.pop("hidden", "64")).split("-"))
        return make_pipeline(StandardScaler(), MLPClassifier(max_iter=80, early_stopping=True, n_iter_no_change=8,
                                                             random_state=seed, **p))
    raise ValueError(family)


def suggest(family: str, trial) -> dict:
    """Bounded search space per family (Optuna trial)."""
    f = trial.suggest_float; i = trial.suggest_int; c = trial.suggest_categorical
    if family == "hgb":
        return dict(learning_rate=f("learning_rate", 0.02, 0.2, log=True), max_leaf_nodes=i("max_leaf_nodes", 8, 64),
                    l2_regularization=f("l2_regularization", 1e-3, 10.0, log=True), min_samples_leaf=i("min_samples_leaf", 10, 100))
    if family == "hgb_wide":
        depth = c("max_depth", ["none", "3", "4", "6", "8"])
        return dict(learning_rate=f("learning_rate", 0.02, 0.2, log=True), max_leaf_nodes=i("max_leaf_nodes", 4, 64),
                    l2_regularization=f("l2_regularization", 1e-3, 10.0, log=True),
                    min_samples_leaf=i("min_samples_leaf", 10, 150), max_features=f("max_features", 0.3, 1.0),
                    max_depth=None if depth == "none" else int(depth), max_iter=i("max_iter", 200, 1000),
                    n_iter_no_change=i("n_iter_no_change", 5, 30), validation_fraction=f("validation_fraction", 0.1, 0.25))
    if family == "lgbm":
        return dict(n_estimators=i("n_estimators", 100, 600), learning_rate=f("learning_rate", 0.02, 0.2, log=True),
                    num_leaves=i("num_leaves", 8, 64), min_child_samples=i("min_child_samples", 10, 100),
                    reg_lambda=f("reg_lambda", 1e-3, 10.0, log=True))
    if family == "xgb":
        return dict(n_estimators=i("n_estimators", 100, 600), learning_rate=f("learning_rate", 0.02, 0.2, log=True),
                    max_depth=i("max_depth", 3, 8), min_child_weight=f("min_child_weight", 1.0, 20.0, log=True),
                    reg_lambda=f("reg_lambda", 1e-3, 10.0, log=True))
    if family == "cat":
        return dict(iterations=i("iterations", 200, 600), learning_rate=f("learning_rate", 0.02, 0.2, log=True),
                    depth=i("depth", 4, 8), l2_leaf_reg=f("l2_leaf_reg", 1.0, 10.0, log=True))
    if family == "lr":
        return dict(C=f("C", 1e-3, 1e2, log=True))
    if family == "mlp":
        return dict(hidden=c("hidden", ["32", "64", "64-32"]), alpha=f("alpha", 1e-5, 1e-2, log=True),
                    learning_rate_init=f("learning_rate_init", 1e-4, 1e-2, log=True))
    raise ValueError(family)


class Scorer(PairScorer):
    """A PairScorer for any candidate family; picklable (module-level class)."""

    def __init__(self, seed: int = 0, features=None, family: str = "hgb", params: dict | None = None):
        super().__init__(seed, features)
        self.family, self.params = family, dict(params if params is not None else HGB_CURRENT)
        self.clf = make_clf(family, self.params, seed)

    def predict(self, feats):
        if len(feats) == 0:
            return np.zeros(0)
        return np.asarray(self.clf.predict_proba(feats[self.features].to_numpy(dtype=float))[:, 1], dtype=float)


def scorer_factory(family: str, params: dict):
    """A class usable wherever the pipeline builds PairScorer(seed=..., features=...)."""
    class Configured(Scorer):
        def __init__(self, seed: int = 0, features=None):
            super().__init__(seed, features, family, params)
    return Configured
