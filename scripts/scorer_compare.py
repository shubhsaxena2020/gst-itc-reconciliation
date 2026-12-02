"""Does the guarantee depend on the scorer? Same pipeline and risk layer, two pair scorers (high noise).

  hgb: histogram gradient boosting (the paper's scorer)
  lr:  logistic regression on standardised features (a much simpler scorer)

The certificate should hold for both; a better scorer should only buy more automation.
Usage: python scripts/scorer_compare.py --seed 3 --out results/scorer_compare
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import PairScorer  # noqa: E402

ALPHAS = [0.001, 0.0025, 0.01]


class LRScorer(PairScorer):
    def __init__(self, seed: int = 0, features=None):
        super().__init__(seed, features)
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def run(seed: int, noise: str = "high") -> dict:
    t0 = time.time()
    base = 1_400_000 + 1000 * seed
    tr = ex._featurize(make_cases("tr", 25, base, noise)); ca = ex._featurize(make_cases("ca", 20, base + 300, noise))
    te = ex._featurize(make_cases("te", 20, base + 600, noise)); gr = ex._featurize(make_cases("gr", 10, base + 900, noise))
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    tr_pr, cal_pr, te_pr, gr_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(te), ex._concat_pr(gr)
    out = dict(seed=seed, noise=noise, scorers={})
    for name, cls in [("hgb", PairScorer), ("lr", LRScorer)]:
        ex.PairScorer = cls  # _oof_assign builds its fold models through this name
        tr_a, tr_raw = ex._oof_assign(tr, seed)
        sc = cls(seed=seed).fit(ftr)
        ca_a, ca_raw = ex._assign(ca, sc); te_a, te_raw = ex._assign(te, sc); gr_a, gr_raw = ex._assign(gr, sc)
        layer = ex.RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
        res = {"argmax_0.5": metrics(te_pr, te_a, (te_a >= 0) & (te_raw >= 0.5))}
        for alpha in ALPHAS:
            lam = layer.certify(cal_pr, ca_a, ca_raw, alpha)
            m = metrics(te_pr, te_a, layer.decide(te_pr, te_a, te_raw))
            res[str(alpha)] = dict(automation=m["automation"], fcr=m["fcr"], recall=m["recall"], certified=bool(np.isfinite(lam)))
        res["argmax_0.5"] = {k: res["argmax_0.5"][k] for k in ("automation", "fcr", "recall")}
        out["scorers"][name] = res
    ex.PairScorer = PairScorer
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/scorer_compare")
    a = ap.parse_args()
    r = run(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"high_s{a.seed:02d}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: {kk: (round(vv["automation"], 4), round(vv["fcr"], 5)) for kk, vv in v.items()} for k, v in r["scorers"].items()}), flush=True)


if __name__ == "__main__":
    main()
