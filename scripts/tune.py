"""Hyper-parameter tuning without touching the test split, plus delta sensitivity (high noise).

For each seed:
1. Grouped 5-fold cross-validation over the 25 TRAINING cases (folds = whole buyer-months) scores every
   configuration by held-out pair log-loss. Test and calibration cases are not used for selection.
2. The best configuration of each model family is refitted on all training cases and run through the full
   pipeline (out-of-fold Platt calibration, grid from the unlabelled batch, certification on the calibration
   cases); the test cases are used only once, to report the outcome, next to the default configuration.
3. Delta sensitivity: the paper's default scorer certified at delta = 0.05, 0.1 and 0.2.

Usage: python scripts/tune.py --seed 3 --out results/tuning
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.features import FEATURES  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import PairScorer  # noqa: E402

HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=ml, l2_regularization=l2)
            for lr, ml, l2 in itertools.product([0.03, 0.06, 0.12], [15, 31, 63], [0.0, 1.0, 5.0])]
LR_GRID = [dict(C=c) for c in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]]
HGB_DEFAULT = dict(learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0)
LR_DEFAULT = dict(C=1.0)
ALPHAS = [0.001, 0.0025, 0.01]
DELTAS = [0.05, 0.1, 0.2]


def make_clf(family: str, params: dict, seed: int):
    if family == "hgb":
        return HistGradientBoostingClassifier(max_iter=400, early_stopping=True, validation_fraction=0.15,
                                              random_state=seed, **params)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **params))


def scorer_class(family: str, params: dict):
    """A PairScorer subclass with the given model, usable wherever the pipeline builds PairScorer(seed, features)."""
    class Configured(PairScorer):
        def __init__(self, seed: int = 0, features=None):
            super().__init__(seed, features)
            self.clf = make_clf(family, params, seed)
    return Configured


def cv_logloss(tr, family: str, params: dict, seed: int, folds: int = 5) -> float:
    ids = np.arange(len(tr)); rng = np.random.default_rng(seed); rng.shuffle(ids)
    losses = []
    for part in np.array_split(ids, folds):
        hold = set(part.tolist())
        fit = pd.concat([tr[i][3] for i in ids if i not in hold], ignore_index=True)
        val = pd.concat([tr[i][3] for i in part], ignore_index=True)
        clf = make_clf(family, params, seed).fit(fit[FEATURES].to_numpy(float), fit["y"].to_numpy())
        p = np.clip(clf.predict_proba(val[FEATURES].to_numpy(float))[:, 1], 1e-6, 1 - 1e-6)
        losses.append(log_loss(val["y"].to_numpy(), p, labels=[0, 1]))
    return float(np.mean(losses))


def pipeline_eval(tr, ca, te, gr, seed: int, cls) -> dict:
    ex.PairScorer = cls
    try:
        ftr = pd.concat([f for *_, f in tr], ignore_index=True)
        tr_pr, cal_pr, te_pr, gr_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(te), ex._concat_pr(gr)
        tr_a, tr_raw = ex._oof_assign(tr, seed)
        sc = cls(seed=seed).fit(ftr)
        ca_a, ca_raw = ex._assign(ca, sc); te_a, te_raw = ex._assign(te, sc); gr_a, gr_raw = ex._assign(gr, sc)
        layer = ex.RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
        out = {}
        for delta in DELTAS:
            ex.DELTA = delta
            for alpha in ALPHAS:
                lam = layer.certify(cal_pr, ca_a, ca_raw, alpha)
                m = metrics(te_pr, te_a, layer.decide(te_pr, te_a, te_raw))
                out[f"d{delta}_a{alpha}"] = dict(automation=m["automation"], fcr=m["fcr"], recall=m["recall"],
                                                 certified=bool(np.isfinite(lam)))
        return out
    finally:
        ex.PairScorer, ex.DELTA = PairScorer, 0.1


def run(seed: int, noise: str = "high") -> dict:
    t0 = time.time()
    base = 1_800_000 + 1000 * seed
    tr = ex._featurize(make_cases("tr", 25, base, noise)); ca = ex._featurize(make_cases("ca", 20, base + 300, noise))
    te = ex._featurize(make_cases("te", 20, base + 600, noise)); gr = ex._featurize(make_cases("gr", 10, base + 900, noise))
    res = dict(seed=seed, noise=noise, cv={}, chosen={}, test={})
    for family, grid, default in [("hgb", HGB_GRID, HGB_DEFAULT), ("lr", LR_GRID, LR_DEFAULT)]:
        cv = [(cv_logloss(tr, family, p, seed), p) for p in grid]
        res["cv"][family] = [dict(params=p, logloss=l) for l, p in cv]
        best = min(cv, key=lambda x: x[0])[1]
        res["chosen"][family] = best
        res["test"][f"{family}_default"] = pipeline_eval(tr, ca, te, gr, seed, scorer_class(family, default))
        res["test"][f"{family}_tuned"] = (res["test"][f"{family}_default"] if best == default
                                          else pipeline_eval(tr, ca, te, gr, seed, scorer_class(family, best)))
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/tuning")
    a = ap.parse_args()
    r = run(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"high_s{a.seed:02d}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(dict(seed=a.seed, chosen=r["chosen"], seconds=r["seconds"])), flush=True)


if __name__ == "__main__":
    main()
