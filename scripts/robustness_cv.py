"""CV-only robustness of the shipped pipeline to perturbed generator assumptions (29 Nov 2026). Spends NO test look.
Pre-registered in CV-LOG.md ("Round 6").

For each scenario, training-role months only are generated (high noise, fresh range base 15,000,000 + 100,000*scenario
+ 1000*seed, k < 50), and three arms are measured at the tool's targets (alpha = 1%, 0.5%, 0.1%):
  frozen   the shipped model and its shipped thresholds (certified on unperturbed synthetic months), applied as-is:
           does the 1 - delta guarantee survive a shift it was not certified for? (no guarantee in theory)
  recert   the shipped model, thresholds re-certified on half of the shifted months exactly as `reconcile certify`
           does on a firm's reviewed months, measured on the other half (5 repeats x both directions)
  retrain  the whole pipeline rebuilt on the shifted months: out-of-fold HGB with the shipped parameters, certified
           with the pre-registered CV procedure (e2e.cv_certified's splits; cv_explore.cv_metric)
Scenarios (profiles of gstrecon.generate.make_case; 'base' is the benchmark itself):
  base          high noise, as the shipped model was trained and certified
  mismatch2x    every genuine-discrepancy rate doubled (about 14% -> 28% of entries)
  concentrated  fewer, larger suppliers (12-30 suppliers, about 13 documents each instead of about 6)
  late_filers   20% of suppliers file late; 70% of their invoices are missing from this month's GSTR-2B
  inv_noise     noisier invoice numbers: re-formatted 85% (was 60%), typo 40% (was 22%)
  seasonal      a seasonal spike: 2.5x the documents per supplier
  combined      all of the above together

Usage: python scripts/robustness_cv.py --out results/robustness [--scen base,...] [--seeds 20] [--workers 4] [--smoke]
       python scripts/robustness_cv.py --out results/robustness --merge
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.generate import make_case  # noqa: E402
from gstrecon.matchers import one_to_one  # noqa: E402

BASE, N_MONTHS, N_SEEDS, SMOKE_SEED = 15_000_000, 50, 20, 99
ALPHAS = [0.01, 0.005, 0.001]
_ALL = dict(n_sup=(12, 30), vol=(2.6, 0.8), late_sup=0.2, late_doc=0.7, noise=dict(fmt=0.85, typo=0.40), vol_mult=2.5)
SCENARIOS = {  # name -> (index for the seed range, make_case kwargs); fixed before any run
    "base": (0, {}),
    "mismatch2x": (1, dict(disc_scale=2.0)),
    "concentrated": (2, dict(profile=dict(n_sup=(12, 30), vol=(2.6, 0.8)))),
    "late_filers": (3, dict(profile=dict(late_sup=0.2, late_doc=0.7))),
    "inv_noise": (4, dict(profile=dict(noise=dict(fmt=0.85, typo=0.40)))),
    "seasonal": (5, dict(profile=dict(vol_mult=2.5))),
    "combined": (6, dict(disc_scale=2.0, profile=_ALL)),
}


def seed0(scen: str, seed: int) -> int:
    return BASE + 100_000 * SCENARIOS[scen][0] + 1000 * seed


def shipped_scores(M, items):
    A, R = [], []
    for c, pr, b2b, f in items:
        sc = M["scorer"].predict(f) if len(f) else np.zeros(0)
        a, raw = one_to_one(f, sc, len(pr), len(b2b))
        A.append(a); R.append(raw)
    return np.concatenate(A), np.concatenate(R)


def _m(pr, a, clear):
    m = metrics(pr, a, clear)
    return dict(automation=m["automation"], fcr=m["fcr"], cleared=m["cleared"], false=m["false_clear"])


def frozen(M, pr, a, raw):
    out = {}
    for al in ALPHAS:
        layer = copy.deepcopy(M["layer"]); layer.lam = M["thresholds"][al]
        out[str(al)] = _m(pr, a, layer.decide(pr, a, raw))
    return out


def recert(M, pr, a, raw, seed, repeats=5):
    """`reconcile certify` on one half of the months (the shipped layer and its grid), measured on the other half."""
    cases = np.unique(pr["case"].to_numpy()); case = pr["case"].to_numpy()
    acc = {str(al): dict(automation=[], fcr=[], over=[], certified=[]) for al in ALPHAS}
    for r in range(repeats):
        perm = np.random.default_rng(seed * 100 + r).permutation(cases)
        halves = [set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])]
        for cal, ev in [(halves[0], halves[1]), (halves[1], halves[0])]:
            mc, me = np.isin(case, list(cal)), np.isin(case, list(ev))
            cpr, epr = pr[mc].reset_index(drop=True), pr[me].reset_index(drop=True)
            for al in ALPHAS:
                layer = copy.deepcopy(M["layer"])
                lam = layer.certify(cpr, a[mc], raw[mc], al)
                m = _m(epr, a[me], layer.decide(epr, a[me], raw[me]))
                d = acc[str(al)]
                d["automation"].append(m["automation"]); d["fcr"].append(m["fcr"])
                d["over"].append(float(m["fcr"] > al)); d["certified"].append(float(np.isfinite(lam)))
    return {al: {k: float(np.mean(v)) for k, v in d.items()} for al, d in acc.items()}


def run_one(args) -> dict:
    scen, seed, n, out, model = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    import cv_explore
    from gstrecon.reconcile import load_model
    t0 = time.time()
    kw = SCENARIOS[scen][1]
    items = ex._featurize([make_case(f"r{k:03d}", seed0(scen, seed) + k, "high", **kw) for k in range(n)])
    pr = ex._concat_pr(items)
    t1 = time.time()
    M = load_model(model)
    a, raw = shipped_scores(M, items)
    res = dict(scenario=scen, seed=seed, months=n, rows=len(pr),
               kinds={k: int(v) for k, v in pr["kind"].value_counts().items()},
               clearable=float((pr["true_2b"] >= 0).mean()), rows_per_month=len(pr) / n,
               frozen=frozen(M, pr, a, raw), recert=recert(M, pr, a, raw, seed))
    S = cv_explore.oof(items, seed, ["base"])["base"]  # the pipeline rebuilt on the shifted months
    res["retrain"] = cv_explore.cv_metric(pr, S["a"], S["s"], seed)
    res["seconds"] = dict(generate=round(t1 - t0, 1), total=round(time.time() - t0, 1))
    f = res["frozen"]
    print(f"{scen} seed {seed}: frozen fcr@1% {f['0.01']['fcr']:.4f} @0.1% {f['0.001']['fcr']:.4f} auto@1% "
          f"{f['0.01']['automation']:.3f} | recert auto@0.1% {res['recert']['0.001']['automation']:.3f} over "
          f"{res['recert']['0.001']['over']:.2f} | retrain auto@0.1% {res['retrain']['0.001']['automation']:.3f} "
          f"({res['seconds']['total']}s)", flush=True)
    d = Path(out, "runs"); d.mkdir(parents=True, exist_ok=True)
    Path(d, f"{scen}_{seed:03d}.json").write_text(json.dumps(res, indent=1))
    return res


def clopper_pearson(k, n):
    """Two-sided 95% exact interval for a binomial rate."""
    from scipy.stats import beta
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def summarise(runs) -> dict:
    out = {}
    for scen in SCENARIOS:
        R = [r for r in runs if r["scenario"] == scen]
        if not R:
            continue
        s = dict(seeds=len(R), rows_per_month=float(np.mean([r["rows_per_month"] for r in R])),
                 clearable=float(np.mean([r["clearable"] for r in R])), frozen={}, recert={}, retrain={})
        for al in map(str, ALPHAS):
            k = sum(r["frozen"][al]["false"] for r in R); n = sum(r["frozen"][al]["cleared"] for r in R)
            s["frozen"][al] = dict(automation=float(np.mean([r["frozen"][al]["automation"] for r in R])),
                                   fcr_pooled=k / n if n else 0.0, fcr_ci95=clopper_pearson(k, n),
                                   false=k, cleared=n,
                                   seeds_over=float(np.mean([r["frozen"][al]["fcr"] > float(al) for r in R])))
            s["recert"][al] = {m: float(np.mean([r["recert"][al][m] for r in R]))
                               for m in ("automation", "fcr", "over", "certified")}
            if al in R[0]["retrain"]:
                s["retrain"][al] = {m: float(np.mean([r["retrain"][al][m] for r in R]))
                                    for m in ("automation", "fcr", "over", "certified")}
        out[scen] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--scen", default=",".join(SCENARIOS))
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--model", default=str(ROOT / "models" / "recon_model.joblib"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.merge:
        scen = a.scen.split(",")
        seeds, n = ([SMOKE_SEED], 6) if a.smoke else (range(a.seeds), N_MONTHS)
        done = {p.stem for p in (out / "runs").glob("*.json")} if not a.smoke else set()
        jobs = [(s, k, n, str(out), a.model) for s in scen for k in seeds if f"{s}_{k:03d}" not in done]
        jobs.sort(key=lambda j: -("combined" in j[0] or "seasonal" in j[0]))  # slowest first
        if a.workers > 1:
            from multiprocessing import Pool
            with Pool(a.workers) as pool:
                list(pool.imap_unordered(run_one, jobs))
        else:
            for j in jobs:
                run_one(j)
    runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    S = summarise(runs)
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    for scen, s in S.items():
        f1, f01 = s["frozen"]["0.01"], s["frozen"]["0.001"]
        print(f"{scen:13s} n={s['seeds']:2d} rows/mo {s['rows_per_month']:6.0f} | frozen @1% auto {f1['automation']:.3f} "
              f"fcr {f1['fcr_pooled'] * 100:.3f}% [{f1['fcr_ci95'][0] * 100:.3f}, {f1['fcr_ci95'][1] * 100:.3f}] @0.1% auto {f01['automation']:.3f} "
              f"fcr {f01['fcr_pooled'] * 100:.3f}% [{f01['fcr_ci95'][0] * 100:.3f}, {f01['fcr_ci95'][1] * 100:.3f}] | recert @0.1% auto "
              f"{s['recert']['0.001']['automation']:.3f} over {s['recert']['0.001']['over']:.2f} | retrain @0.1% auto "
              f"{s['retrain'].get('0.001', {}).get('automation', float('nan')):.3f} over "
              f"{s['retrain'].get('0.001', {}).get('over', float('nan')):.2f}")


if __name__ == "__main__":
    main()
