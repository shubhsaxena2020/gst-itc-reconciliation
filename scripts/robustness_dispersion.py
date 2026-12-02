"""Post-hoc diagnostic for the robustness study (NOT pre-registered; CV-LOG round 6): why re-certification at 1% fails
its validity criterion in the 'combined' scenario. Learn-then-Test's binomial bound treats the cleared entries as
independent; this measures how far false clearances depart from that (Pearson dispersion of per-month false-clearance
counts at the shipped thresholds; 1 = binomial) and which kinds of entries are falsely cleared.
Same months as scripts/robustness_cv.py (seeds 0..n-1 of each scenario's registered range); training-role months only.
usage: python scripts/robustness_dispersion.py --out results/robustness/dispersion.json [--seeds 4]"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.generate import make_case  # noqa: E402
from gstrecon.reconcile import load_model  # noqa: E402
import robustness_cv as rob  # noqa: E402


def dispersion(false_m: np.ndarray, n_m: np.ndarray) -> float:
    keep = n_m > 0
    f, n = false_m[keep], n_m[keep]
    p = f.sum() / n.sum()
    if p <= 0 or p >= 1 or len(f) < 2:
        return float("nan")
    return float(((f - n * p) ** 2 / (n * p * (1 - p))).sum() / (len(f) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/robustness/dispersion.json")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--scen", default="base,late_filers,concentrated,combined")
    a = ap.parse_args()
    import warnings
    warnings.filterwarnings("ignore")
    M = load_model(ROOT / "models" / "recon_model.joblib")
    res = {}
    for scen in a.scen.split(","):
        acc = {str(al): dict(false=[], cleared=[], kinds={}, same_supplier=0, total_false=0) for al in (0.01, 0.001)}
        for seed in range(a.seeds):
            kw = rob.SCENARIOS[scen][1]
            items = ex._featurize([make_case(f"r{k:03d}", rob.seed0(scen, seed) + k, "high", **kw)
                                   for k in range(rob.N_MONTHS)])
            pr = ex._concat_pr(items)
            a_, raw = rob.shipped_scores(M, items)
            wrong = ~ex._correct(pr, a_)
            for al in (0.01, 0.001):
                layer = copy.deepcopy(M["layer"]); layer.lam = M["thresholds"][al]
                clear = layer.decide(pr, a_, raw); fc = clear & wrong
                d = acc[str(al)]
                by = pr.assign(fc=fc, cl=clear).groupby("case")
                d["false"] += by["fc"].sum().tolist(); d["cleared"] += by["cl"].sum().tolist()
                for k, v in pr.loc[fc, "kind"].value_counts().items():
                    d["kinds"][k] = d["kinds"].get(k, 0) + int(v)
                # false clearances that share a month and a supplier (PAN) with another false clearance
                g = pr.loc[fc].groupby(["case", "pan"]).size()
                d["same_supplier"] += int(g[g > 1].sum()); d["total_false"] += int(fc.sum())
            print(scen, seed, "done", flush=True)
        res[scen] = {al: dict(months=len(d["false"]), false=int(np.sum(d["false"])), cleared=int(np.sum(d["cleared"])),
                              dispersion=dispersion(np.array(d["false"]), np.array(d["cleared"])),
                              false_by_kind=d["kinds"],
                              share_clustered=d["same_supplier"] / d["total_false"] if d["total_false"] else 0.0)
                     for al, d in acc.items()}
        print(scen, json.dumps(res[scen]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
