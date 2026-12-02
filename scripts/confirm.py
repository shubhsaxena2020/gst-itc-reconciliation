"""Confirmatory run (28 Nov 2026): LightGBM vs the current HGB, one pre-registered test with enough power.

Fixed in NOTES.md ("Confirmatory run ... FIXED BEFORE THE RUN") before this ran:
  - candidate: LightGBM, tuned per seed exactly as in the e2e run (Optuna TPE, 12 trials, grouped 3-fold CV log-loss on
    the training months); chosen from tonight's three 10-seed comparisons by the largest standardised paired CV effect
    (LightGBM 0.448, two-stage 0.443, extended features 0.390; two-stage would have needed a lead of more than 0.1)
  - months: ALL newly generated, base 7_000_000 + 1000*seed (training k < 50 at +0, calibration +300, test +600,
    grid +900); 60 seeds; 50 training months, so each certification half of the CV metric has ~25 months (~10,900
    entries, about 4.7 times the ~2,300 clean clearances certification at 0.1% needs)
  - decision: the pre-registered rule (`e2e.decide_automation`): CV certified automation at alpha = 0.1% on the training
    months, eligibility on CV false-clearance at 0.1% and 1%, one-sided paired t-test across the 60 seeds at
    alpha = 0.05 / 4 = 0.0125 (Bonferroni over tonight's three earlier comparisons plus this one)
  - test months (fresh by construction) are reported for both arms and never enter the decision
Usage: python scripts/confirm.py --out results/confirm [--smoke] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e2e as E  # noqa: E402
from gstrecon.models import HGB_CURRENT  # noqa: E402

CFG = dict(seeds=list(range(60)), trials=12, folds=3, n_tr=50, n_ca=20, n_te=20, n_gr=10, noise="high", base=7_000_000,
           disc_scale=1.0)
SMOKE = dict(seeds=[0, 1], trials=2, folds=2, n_tr=6, n_ca=4, n_te=3, n_gr=2, noise="high", base=7_000_000, disc_scale=1.0)
ALPHA = 0.05 / 4
CAND = "lgbm"


def run_seed(args) -> dict:
    seed, cfg, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    t0 = time.time()
    tr, ca, te, gr = E.months(cfg, seed)
    res = dict(seed=seed, cfg={k: v for k, v in cfg.items() if k != "seeds"}, families={})
    cur, _ = E.pipeline(tr, ca, te, gr, seed, "hgb", HGB_CURRENT, cfg["folds"])
    res["current_hgb"] = dict(params=HGB_CURRENT, test=cur, cv_auto=cur["cv_auto"])
    tuned = E.tune(tr, CAND, seed, cfg)
    tuned["test"], _ = E.pipeline(tr, ca, te, gr, seed, CAND, tuned["params"], cfg["folds"])
    tuned["cv_auto"] = tuned["test"]["cv_auto"]
    res["families"][CAND] = tuned
    res["seconds"] = round(time.time() - t0, 1)
    print(f"seed {seed}: cv auto@0.1% hgb {cur['cv_auto']['0.001']['automation']:.3f} lgbm "
          f"{tuned['cv_auto']['0.001']['automation']:.3f} | test@0.1% hgb {cur['alphas']['0.001']['automation']:.3f} lgbm "
          f"{tuned['test']['alphas']['0.001']['automation']:.3f} ({res['seconds']}s)", flush=True)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:02d}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def summarise(results) -> dict:
    from scipy import stats
    S = dict(decision=E.decide_automation(results, [CAND], alpha=ALPHA), seeds=len(results), alpha=ALPHA, test={})
    for a in map(str, E.ALPHAS):
        row = {}
        for arm, get in [("current", lambda r: r["current_hgb"]["test"]), (CAND, lambda r: r["families"][CAND]["test"])]:
            xs = [get(r)["alphas"][a] for r in results]
            row[arm] = dict(automation=float(np.mean([x["automation"] for x in xs])), fcr=float(np.mean([x["fcr"] for x in xs])),
                            certified=int(sum(x["certified"] for x in xs)), over_target=int(sum(x["fcr"] > float(a) for x in xs)),
                            false_clear=int(sum(x["false_clear"] for x in xs)))
        c = np.array([r["current_hgb"]["test"]["alphas"][a]["automation"] for r in results])
        g = np.array([r["families"][CAND]["test"]["alphas"][a]["automation"] for r in results])
        row["diff"] = float((g - c).mean())
        row["p_two_sided"] = float(stats.ttest_rel(g, c).pvalue) if len(results) > 1 and np.any(g != c) else 1.0
        S["test"][a] = row
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/confirm")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = dict(SMOKE if a.smoke else CFG)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, cfg, str(out)) for s in cfg["seeds"]]
    if a.workers <= 1:
        results = [run_seed(j) for j in jobs]
    else:
        from multiprocessing import Pool
        with Pool(min(a.workers, len(jobs))) as pool:
            results = sorted(pool.map(run_seed, jobs, chunksize=1), key=lambda r: r["seed"])
    S = summarise(results); S["smoke"] = a.smoke
    (out / "confirm_summary.json").write_text(json.dumps(S, indent=1, default=float))
    d = S["decision"]
    print(f"decision: LightGBM {'ADOPTED' if d['promote'] else 'not adopted'} (CV auto@0.1% current "
          f"{d['table']['current']['auto_mean']:.4f} vs lgbm {d['table'][CAND]['auto_mean']:.4f}, p = {d['p_value']:.4g}, "
          f"level {d['level']}, eligible {d['eligible']})", flush=True)
    print("test:", json.dumps(S["test"], default=float), flush=True)


if __name__ == "__main__":
    main()
