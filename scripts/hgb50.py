"""HGB with 50 training months (28 Nov 2026): re-tuned HGB and monotone-constrained HGB vs the current HGB.

Fixed in NOTES.md ("HGB-50 study ... FIXED BEFORE THE RUN") before this ran:
  - arms: current HGB (HGB_CURRENT); `hgb_tuned` = HGB tuned per seed exactly as LightGBM was in the confirmatory run
    (Optuna TPE, 12 trials, grouped 3-fold CV log-loss on the training months, search space `models.suggest("hgb")`);
    `hgb_mono` = HGB_CURRENT plus monotone constraints `models.monotone_cst(FEATURES)`
  - months: ALL newly generated, base 8_000_000 + 1000*seed (training k < 50 at +0, calibration +300, test +600,
    grid +900); never used before (the largest earlier range ends below 7_060_000)
  - decision: per arm, the pre-registered metric (CV certified automation at alpha = 0.1% on the training months,
    `e2e.cv_certified`), eligibility on mean CV false-clearance <= target at 0.1% and 1%, one-sided paired t-test vs the
    current HGB across seeds at p < 0.05 / 11 (Bonferroni over every earlier comparison against the current HGB: 6 e2e
    families, extended features, two-stage, LightGBM confirm, plus these 2). If both pass, the higher CV mean is adopted.
  - test months are reported for all arms and never enter the decision
  - calibration (Platt / isotonic / beta / raw score) is re-certified on the current arm's scores as a DIAGNOSTIC only
Usage: python scripts/hgb50.py --out results/hgb50 [--smoke] [--workers 4]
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
from gstrecon.features import FEATURES  # noqa: E402
from gstrecon.models import HGB_CURRENT, monotone_cst  # noqa: E402

N_SEEDS = 72  # fixed in NOTES before the run
CFG = dict(seeds=list(range(N_SEEDS)), trials=12, folds=3, n_tr=50, n_ca=20, n_te=20, n_gr=10, noise="high",
           base=8_000_000, disc_scale=1.0)
SMOKE = dict(seeds=[0, 1], trials=2, folds=2, n_tr=6, n_ca=4, n_te=3, n_gr=2, noise="high", base=8_000_000, disc_scale=1.0)
LOOKS = 11
ALPHA = 0.05 / LOOKS
ARMS = ["hgb_tuned", "hgb_mono"]
CALIBS = ["platt", "isotonic", "beta", "raw"]
MONO = dict(HGB_CURRENT, monotonic_cst=monotone_cst(FEATURES))


def run_seed(args) -> dict:
    seed, cfg, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    t0 = time.time()
    tr, ca, te, gr = E.months(cfg, seed)
    res = dict(seed=seed, cfg={k: v for k, v in cfg.items() if k != "seeds"}, families={})
    cur, _ = E.pipeline(tr, ca, te, gr, seed, "hgb", HGB_CURRENT, cfg["folds"], calib_diag=CALIBS)
    res["current_hgb"] = dict(params=HGB_CURRENT, test=cur, cv_auto=cur["cv_auto"])
    t1 = time.time()
    tuned = E.tune(tr, "hgb", seed, cfg)
    tuned["test"], _ = E.pipeline(tr, ca, te, gr, seed, "hgb", tuned["params"], cfg["folds"])
    tuned["cv_auto"] = tuned["test"]["cv_auto"]; tuned["seconds"] = round(time.time() - t1, 1)
    res["families"]["hgb_tuned"] = tuned
    t2 = time.time()
    mono, _ = E.pipeline(tr, ca, te, gr, seed, "hgb", MONO, cfg["folds"])
    res["families"]["hgb_mono"] = dict(params=MONO, test=mono, cv_auto=mono["cv_auto"], seconds=round(time.time() - t2, 1))
    res["seconds"] = round(time.time() - t0, 1)
    g = lambda d: d["cv_auto"]["0.001"]["automation"]  # noqa: E731
    print(f"seed {seed}: cv auto@0.1% cur {g(res['current_hgb']):.3f} tuned {g(tuned):.3f} mono "
          f"{g(res['families']['hgb_mono']):.3f} | test@0.1% cur {cur['alphas']['0.001']['automation']:.3f} tuned "
          f"{tuned['test']['alphas']['0.001']['automation']:.3f} mono {mono['alphas']['0.001']['automation']:.3f} "
          f"({res['seconds']}s)", flush=True)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:02d}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def decide(results) -> dict:
    """Each arm tested on its own against the current HGB at ALPHA; adopt the passing arm with the higher CV mean."""
    per = {arm: E.decide_automation(results, [arm], alpha=ALPHA) for arm in ARMS}  # one family -> level = ALPHA
    passed = [a for a in ARMS if per[a]["promote"]]
    chosen = max(passed, key=lambda a: per[a]["table"][a]["auto_mean"]) if passed else "hgb_current"
    return dict(alpha=ALPHA, looks=LOOKS, per_arm=per, passed=passed, chosen=chosen)


def summarise(results) -> dict:
    from scipy import stats
    S = dict(decision=decide(results), seeds=len(results), test={}, calib_diag={})
    arms = [("current", lambda r: r["current_hgb"]["test"])] + [(a, (lambda a: lambda r: r["families"][a]["test"])(a))
                                                                 for a in ARMS]
    for a in map(str, E.ALPHAS):
        row = {}
        for arm, get in arms:
            xs = [get(r)["alphas"][a] for r in results]
            row[arm] = dict(automation=float(np.mean([x["automation"] for x in xs])), fcr=float(np.mean([x["fcr"] for x in xs])),
                            certified=int(sum(x["certified"] for x in xs)), over_target=int(sum(x["fcr"] > float(a) for x in xs)),
                            false_clear=int(sum(x["false_clear"] for x in xs)))
        c = np.array([r["current_hgb"]["test"]["alphas"][a]["automation"] for r in results])
        for arm in ARMS:
            g = np.array([r["families"][arm]["test"]["alphas"][a]["automation"] for r in results])
            row[arm]["diff"] = float((g - c).mean())
            row[arm]["p_two_sided"] = float(stats.ttest_rel(g, c).pvalue) if len(results) > 1 and np.any(g != c) else 1.0
        S["test"][a] = row
        diag = {}
        for kind in CALIBS:
            xs = [r["current_hgb"]["test"]["calib_diag"][kind][a] for r in results]
            diag[kind] = dict(automation=float(np.mean([x["automation"] for x in xs])),
                              fcr=float(np.mean([x["fcr"] for x in xs])), certified=int(sum(x["certified"] for x in xs)),
                              over_target=int(sum(x["fcr"] > float(a) for x in xs)))
        S["calib_diag"][a] = diag
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/hgb50")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="*", help="run only these seeds (timing check); no summary")
    a = ap.parse_args()
    cfg = dict(SMOKE if a.smoke else CFG)
    if a.seeds:
        cfg["seeds"] = a.seeds
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, cfg, str(out)) for s in cfg["seeds"]]
    if a.workers <= 1:
        results = [run_seed(j) for j in jobs]
    else:
        from multiprocessing import Pool
        with Pool(min(a.workers, len(jobs))) as pool:
            results = sorted(pool.map(run_seed, jobs, chunksize=1), key=lambda r: r["seed"])
    if a.seeds:
        return
    S = summarise(results); S["smoke"] = a.smoke
    (out / "hgb50_summary.json").write_text(json.dumps(S, indent=1, default=float))
    d = S["decision"]
    for arm in ARMS:
        x = d["per_arm"][arm]
        print(f"{arm}: CV auto@0.1% current {x['table']['current']['auto_mean']:.4f} vs {x['table'][arm]['auto_mean']:.4f}, "
              f"p = {x['p_value']:.4g} (level {ALPHA:.5f}), eligible {bool(x['eligible'])}, "
              f"{'PASSES' if x['promote'] else 'does not pass'}", flush=True)
    print(f"decision: {d['chosen']}", flush=True)
    print("test:", json.dumps(S["test"], default=float), flush=True)
    print("calibration diagnostic:", json.dumps(S["calib_diag"], default=float), flush=True)


if __name__ == "__main__":
    main()
