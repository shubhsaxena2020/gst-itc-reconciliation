"""Runtime per buyer-month and grouped permutation importance of the learned scorer.

python scripts/explain.py --out results/explain.json
"""
import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gstrecon.features import build  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import PairScorer, one_to_one  # noqa: E402

GROUPS = {
    "GSTIN / PAN agreement and checksum repair": ["gstin_eq", "gstin_fixed_eq", "pan_eq", "gstin_ham", "pr_gstin_ok"],
    "Invoice-number agreement and similarity": ["inv_raw_eq", "inv_norm_eq", "inv_digits_eq", "inv_sim", "inv_jw", "inv_lev", "inv_num_logdiff"],
    "Amount, tax and rate agreement": ["taxable_absdiff_log", "taxable_reldiff", "itc_absdiff_log", "total_reldiff", "rate_eq", "tax_type_eq", "log_itc"],
    "Document type and date": ["doc_eq", "sign_eq", "date_diff", "date_swap_eq"],
    "Neighbourhood (competition between candidates)": ["n_cand_pr", "n_cand_b2b", "sim_rank", "sim_gap", "amt_rank", "n_same_amount"],
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/explain.json"); a = ap.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    out = {}
    tr = [build(c) for c in make_cases("tr", 25, 800_000, "high")]
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    t = time.time(); sc = PairScorer(seed=0).fit(ftr); out["train_seconds"] = round(time.time() - t, 2)
    te_cases = make_cases("te", 20, 800_600, "high")
    times, rows = [], []
    te = []
    for c in te_cases:
        t = time.time()
        pr, b2b, f = build(c)
        p = sc.predict(f)
        one_to_one(f, p, len(pr), len(b2b))
        times.append(time.time() - t); rows.append(len(pr)); te.append((pr, b2b, f))
    out["seconds_per_case"] = dict(mean=float(np.mean(times)), max=float(np.max(times)))
    out["rows_per_case"] = dict(mean=float(np.mean(rows)), max=int(np.max(rows)))
    fte = pd.concat([f for *_, f in te], ignore_index=True)
    X = fte[sc.features].to_numpy(dtype=float); y = fte["y"].to_numpy()

    def logloss(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    base = logloss(sc.clf.predict_proba(X)[:, 1])
    rng = np.random.default_rng(0)
    imp = {}
    for g, cols in GROUPS.items():
        idx = [sc.features.index(c) for c in cols]
        deltas = []
        for _ in range(3):
            Xp = X.copy(); perm = rng.permutation(len(X))
            Xp[:, idx] = X[perm][:, idx]  # permute the group jointly
            deltas.append(logloss(sc.clf.predict_proba(Xp)[:, 1]) - base)
        imp[g] = float(np.mean(deltas))
    out["base_logloss"] = base
    out["group_importance_logloss_increase"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
