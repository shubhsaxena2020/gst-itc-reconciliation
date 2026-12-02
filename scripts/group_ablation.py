"""Feature-group ablation (high noise): retrain without each feature group and rerun the full certified pipeline.

Complements permutation importance (which only shows what a trained model relies on): here the model is retrained,
so other groups can compensate, and the effect is measured on certified automation and FCR.
Usage: python scripts/group_ablation.py --seed 3 --out results/group_ablation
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
from gstrecon.features import FEATURES  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import PairScorer  # noqa: E402

GROUPS = {
    "identity": ["gstin_eq", "gstin_fixed_eq", "pan_eq", "gstin_ham", "pr_gstin_ok"],
    "invoice_number": ["inv_raw_eq", "inv_norm_eq", "inv_digits_eq", "inv_sim", "inv_jw", "inv_lev", "inv_num_logdiff"],
    "amount_tax_rate": ["taxable_absdiff_log", "taxable_reldiff", "itc_absdiff_log", "total_reldiff", "rate_eq", "tax_type_eq", "log_itc"],
    "document_date": ["doc_eq", "sign_eq", "date_diff", "date_swap_eq"],
    "neighbourhood": ["n_cand_pr", "n_cand_b2b", "sim_rank", "sim_gap", "amt_rank", "n_same_amount"],
}
ALPHAS = [0.001, 0.01]


def run(seed: int, noise: str = "high") -> dict:
    t0 = time.time()
    base = 2_000_000 + 1000 * seed
    tr = ex._featurize(make_cases("tr", 25, base, noise)); ca = ex._featurize(make_cases("ca", 20, base + 300, noise))
    te = ex._featurize(make_cases("te", 20, base + 600, noise)); gr = ex._featurize(make_cases("gr", 10, base + 900, noise))
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    tr_pr, cal_pr, te_pr, gr_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(te), ex._concat_pr(gr)
    out = dict(seed=seed, noise=noise, variants={})
    for name, drop in [("full", [])] + [(f"without_{g}", f) for g, f in GROUPS.items()]:
        feats = [f for f in FEATURES if f not in drop]
        tr_a, tr_raw = ex._oof_assign(tr, seed, features=feats)
        sc = PairScorer(seed=seed, features=feats).fit(ftr)
        ca_a, ca_raw = ex._assign(ca, sc); te_a, te_raw = ex._assign(te, sc); gr_a, gr_raw = ex._assign(gr, sc)
        layer = ex.RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
        res = {}
        for alpha in ALPHAS:
            lam = layer.certify(cal_pr, ca_a, ca_raw, alpha)
            m = metrics(te_pr, te_a, layer.decide(te_pr, te_a, te_raw))
            res[str(alpha)] = dict(automation=m["automation"], fcr=m["fcr"], recall=m["recall"], certified=bool(np.isfinite(lam)))
        out["variants"][name] = res
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/group_ablation")
    a = ap.parse_args()
    r = run(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"high_s{a.seed:02d}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: {a: (round(v["automation"], 3), round(v["fcr"], 5)) for a, v in d.items()} for k, d in r["variants"].items()}), flush=True)


if __name__ == "__main__":
    main()
