"""Calibration-size sensitivity and within-case dependence (high noise).

For each seed: train the scorer once, then certify the plain policy on the first m of 40 calibration cases
(m = 5, 10, 20, 40) and measure automation and false-clearance rate on 20 unseen test cases. Also reports how
strongly false clearances cluster within a buyer-month: the dispersion ratio of per-case false-clearance counts
against the binomial model the certificate assumes (1 = no extra clustering).

Usage: python scripts/sensitivity.py --seed 3 --out results/sensitivity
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
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.experiment import RiskLayer, _assign, _concat_pr, _correct, _featurize, _oof_assign  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import PairScorer  # noqa: E402

SIZES = [5, 10, 20, 40]
ALPHAS = [0.001, 0.0025, 0.01]


def dispersion(pr, a, clear):
    """Pearson dispersion ratio of per-case false-clearance counts under a common-rate binomial model."""
    false = (~_correct(pr, a)) & clear
    g = pd.DataFrame(dict(case=pr["case"].to_numpy(), n=clear.astype(int), k=false.astype(int))).groupby("case").sum()
    g = g[g.n > 0]
    p = g.k.sum() / g.n.sum()
    if p == 0 or len(g) < 2:
        return dict(ratio=None, cases=int(len(g)), false=int(g.k.sum()))
    chi = (((g.k - g.n * p) ** 2) / (g.n * p * (1 - p))).sum()
    return dict(ratio=float(chi / (len(g) - 1)), cases=int(len(g)), false=int(g.k.sum()))


def run(seed: int, noise: str = "high") -> dict:
    t0 = time.time()
    base = 1_200_000 + 1000 * seed
    tr = _featurize(make_cases("tr", 25, base, noise))
    ca = _featurize(make_cases("ca", max(SIZES), base + 100, noise))
    te = _featurize(make_cases("te", 20, base + 600, noise))
    gr = _featurize(make_cases("gr", 10, base + 900, noise))
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    tr_pr, te_pr, gr_pr = _concat_pr(tr), _concat_pr(te), _concat_pr(gr)
    tr_a, tr_raw = _oof_assign(tr, seed)
    scorer = PairScorer(seed=seed).fit(ftr)
    te_a, te_raw = _assign(te, scorer); gr_a, gr_raw = _assign(gr, scorer)
    layer = RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
    out = dict(seed=seed, noise=noise, sizes={})
    for m in SIZES:
        sub = ca[:m]
        cal_pr = _concat_pr(sub); ca_a, ca_raw = _assign(sub, scorer)
        res = {}
        for alpha in ALPHAS:
            lam = layer.certify(cal_pr, ca_a, ca_raw, alpha)
            clr = layer.decide(te_pr, te_a, te_raw)
            mt = metrics(te_pr, te_a, clr)
            res[str(alpha)] = dict(automation=mt["automation"], fcr=mt["fcr"], certified=bool(np.isfinite(lam)),
                                   cal_entries=int(len(cal_pr)))
            if m == 20 and alpha == 0.01:
                out["dispersion_test"] = dispersion(te_pr, te_a, clr)
                out["dispersion_cal"] = dispersion(cal_pr, ca_a, layer.decide(cal_pr, ca_a, ca_raw))
        out["sizes"][str(m)] = res
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/sensitivity")
    a = ap.parse_args()
    r = run(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"high_s{a.seed:02d}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "sizes"}), flush=True)


if __name__ == "__main__":
    main()
