"""Experiment: rule-first hybrid on the GST benchmark (high noise).

Rule: exact GSTIN + equal normalised invoice number + exact taxable value and tax, unique on both sides.
The certified model (current HGB) handles only the residual; the combined policy is certified on the calibration
months. Compared with the model alone and the rule alone at alpha = 1%, 0.5%, 0.1%.
Usage: python scripts/gst_hybrid.py --seed 3 --out results/gst_hybrid [--small]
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
from gstrecon.hybrid import certify_combined, residual_items, rule_unique  # noqa: E402
from gstrecon.matchers import PairScorer  # noqa: E402
from gstrecon.risk import coverage_grid  # noqa: E402

ALPHAS = [0.01, 0.005, 0.001]


def exact_rule(f):
    return ((f.gstin_eq == 1) & (f.inv_norm_eq == 1) & (f.taxable_absdiff_log == 0) & (f.itc_absdiff_log == 0)).to_numpy()


def run(seed: int, small: bool = False, noise: str = "high") -> dict:
    t0 = time.time()
    n = dict(tr=8, ca=8, te=6, gr=4) if small else dict(tr=25, ca=20, te=20, gr=10)
    base = 2_500_000 + 1000 * seed
    tr = ex._featurize(make_cases("tr", n["tr"], base, noise)); ca = ex._featurize(make_cases("ca", n["ca"], base + 300, noise))
    te = ex._featurize(make_cases("te", n["te"], base + 600, noise)); gr = ex._featurize(make_cases("gr", n["gr"], base + 900, noise))
    tr_pr, ca_pr, te_pr, gr_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(te), ex._concat_pr(gr)
    tr_a, tr_raw = ex._oof_assign(tr, seed)
    sc = PairScorer(seed=seed).fit(pd.concat([f for *_, f in tr], ignore_index=True))
    ca_a, ca_raw = ex._assign(ca, sc); te_a, te_raw = ex._assign(te, sc); gr_a, gr_raw = ex._assign(gr, sc)
    layer = ex.RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
    out = dict(seed=seed, small=small, model={}, hybrid={})
    for alpha in ALPHAS:
        lam = layer.certify(ca_pr, ca_a, ca_raw, alpha)
        m = metrics(te_pr, te_a, layer.decide(te_pr, te_a, te_raw))
        out["model"][str(alpha)] = dict(certified=bool(np.isfinite(lam)), automation=m["automation"], fcr=m["fcr"])
    # rule alone
    ra_ca, rc_ca = rule_unique(ca, exact_rule); ra_te, rc_te = rule_unique(te, exact_rule); ra_gr, rc_gr = rule_unique(gr, exact_rule)
    m = metrics(te_pr, ra_te, rc_te)
    out["rule"] = dict(automation=m["automation"], fcr=m["fcr"], cleared=int(rc_te.sum()), false_clear=m["false_clear"])
    # hybrid
    ca_true = ca_pr["true_2b"].to_numpy()
    n_r = int(rc_ca.sum()); k_r = int((rc_ca & ((ra_ca != ca_true) | (ca_true < 0))).sum())
    ca_ra, ca_rr = ex._assign(residual_items(ca, ra_ca), sc); te_ra, te_rr = ex._assign(residual_items(te, ra_te), sc)
    gr_ra, gr_rr = ex._assign(residual_items(gr, ra_gr), sc)
    c_ca = layer.conf(ca_pr, ca_ra, ca_rr); c_te = layer.conf(te_pr, te_ra, te_rr); c_gr = layer.conf(gr_pr, gr_ra, gr_rr)
    fin_ca = np.isfinite(c_ca) & ~rc_ca; fin_te = np.isfinite(c_te) & ~rc_te; fin_gr = np.isfinite(c_gr) & ~rc_gr
    false_ca = ((ca_ra != ca_true) | (ca_true < 0)).astype(int)
    grid = coverage_grid(c_gr[fin_gr], start=0.0)  # unlabelled grid months, residual scores
    for alpha in ALPHAS:
        ok, lam = certify_combined(n_r, k_r, c_ca[fin_ca], false_ca[fin_ca], grid, alpha)
        mc = fin_te & (c_te >= lam) if (ok and np.isfinite(lam)) else np.zeros(len(te_pr), bool)
        clear = (rc_te | mc) if ok else np.zeros(len(te_pr), bool)
        m = metrics(te_pr, np.where(rc_te, ra_te, np.where(mc, te_ra, -1)), clear)
        out["hybrid"][str(alpha)] = dict(certified=bool(ok), automation=m["automation"], fcr=m["fcr"], model_added=int(mc.sum()))
    out["entries"] = int(len(te_pr)); out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", default="results/gst_hybrid")
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    r = run(a.seed, a.small)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"high_s{a.seed:02d}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("rule", "model", "hybrid")}, default=float), flush=True)


if __name__ == "__main__":
    main()
