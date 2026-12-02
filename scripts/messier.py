"""Robustness to messier books: genuine-discrepancy rates multiplied by 1, 2 and 3 (high noise).

At each scale the firm's own data (training, calibration, grid and test cases) share that discrepancy rate.
Reports the proposed policy at alpha = 0.1% and 1%, and the rule-based and fuzzy baselines.
Usage: python scripts/messier.py --seed 3 --out results/messier
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import PairScorer, fuzzy, rule_based  # noqa: E402

SCALES = [1.0, 2.0, 3.0]
ALPHAS = [0.001, 0.01]


def run(seed: int, noise: str = "high") -> dict:
    t0 = time.time()
    out = dict(seed=seed, noise=noise, scales={})
    for k, sc in enumerate(SCALES):
        base = 1_600_000 + 10_000 * k + 1000 * seed
        mk = lambda p, n, off: ex._featurize(make_cases(p, n, base + off, noise, disc_scale=sc))  # noqa: E731
        tr, ca, te, gr = mk("tr", 25, 0), mk("ca", 20, 300), mk("te", 20, 600), mk("gr", 10, 900)
        ftr = pd.concat([f for *_, f in tr], ignore_index=True)
        tr_pr, cal_pr, te_pr, gr_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(te), ex._concat_pr(gr)
        tr_a, tr_raw = ex._oof_assign(tr, seed)
        scorer = PairScorer(seed=seed).fit(ftr)
        ca_a, ca_raw = ex._assign(ca, scorer); te_a, te_raw = ex._assign(te, scorer); gr_a, gr_raw = ex._assign(gr, scorer)
        layer = ex.RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
        res = dict(discrepancy_share=float((te_pr["true_2b"] < 0).mean()))
        for name, fn in [("rule_based", rule_based), ("fuzzy", fuzzy)]:
            a, _ = ex._det(te, fn)
            m = metrics(te_pr, a, a >= 0); res[name] = dict(automation=m["automation"], fcr=m["fcr"])
        for alpha in ALPHAS:
            lam = layer.certify(cal_pr, ca_a, ca_raw, alpha)
            m = metrics(te_pr, te_a, layer.decide(te_pr, te_a, te_raw))
            res[f"ours_{alpha}"] = dict(automation=m["automation"], fcr=m["fcr"], recall=m["recall"],
                                        certified=bool(np.isfinite(lam)))
        out["scales"][str(sc)] = res
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/messier")
    a = ap.parse_args()
    r = run(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"high_s{a.seed:02d}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({s: {k: (round(v["automation"], 3), round(v["fcr"], 5)) for k, v in d.items() if isinstance(v, dict)}
                      for s, d in r["scales"].items()}), flush=True)


if __name__ == "__main__":
    main()
