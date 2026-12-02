"""HGB v2 study (28 Nov 2026): against the re-tuned HGB (the HGB-50 study's winner), test a wider HGB search space and
more training months.

Fixed in NOTES.md ("HGB v2 study ... FIXED BEFORE THE RUN") before this ran:
  - baseline `tuned50`: HGB re-tuned per seed exactly as in the HGB-50 study (Optuna TPE, 12 trials, grouped 3-fold CV
    log-loss, `models.suggest("hgb")`), 50 training months
  - `wide50`: HGB with early stopping, depth and feature bagging also tuned (`models.suggest("hgb_wide")`), 24 trials,
    the same 50 training months
  - `tuned100`: the baseline procedure on 100 training months (the first 50 are the baseline's months)
  - metric: the pre-registered CV certified automation at alpha = 0.1% (`e2e.cv_certified`), computed for EVERY arm on
    the out-of-fold scores of the same 50 months (the baseline's), so more training data cannot raise the metric
    through larger certification halves; eligibility on mean CV false-clearance <= target at 0.1% and 1%
  - decision: each arm vs the baseline, one-sided paired t-test across seeds at p < 0.05 / 13 (Bonferroni over the 11
    earlier comparisons plus these 2); if both pass, the higher CV mean is adopted
  - months: base 9_000_000 + 1000*seed (training +0, k < 100; calibration +300; test +600; grid +900), never used before
  - test months reported for all arms, never used for the decision
Usage: python scripts/hgb_v2.py --out results/hgb_v2 [--seed-from 0 --seed-to 36] [--workers 4] [--smoke]
       python scripts/hgb_v2.py --out results/hgb_v2 --merge   (summary over every seed file in <out>/seeds)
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
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.generate import make_case  # noqa: E402

N_SEEDS = 64  # fixed in NOTES before the run
CFG = dict(seeds=list(range(N_SEEDS)), trials=12, wide_trials=24, folds=3, n_tr=50, n_more=100, n_ca=20, n_te=20,
           n_gr=10, noise="high", base=9_000_000, disc_scale=1.0)
SMOKE = dict(seeds=[0, 1], trials=2, wide_trials=2, folds=2, n_tr=6, n_more=9, n_ca=4, n_te=3, n_gr=2, noise="high",
             base=9_000_000, disc_scale=1.0)
LOOKS = 13
ALPHA = 0.05 / LOOKS
ARMS = ["wide50", "tuned100"]


def run_seed(args) -> dict:
    seed, cfg, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    t0 = time.time()
    tr, ca, te, gr = E.months(cfg, seed)
    b = cfg["base"] + 1000 * seed
    more = tr + ex._featurize([make_case(f"tr{k:03d}", b + k, cfg["noise"]) for k in range(cfg["n_tr"], cfg["n_more"])])
    base_cases = sorted({c for c in ex._concat_pr(tr)["case"]})
    res = dict(seed=seed, cfg={k: v for k, v in cfg.items() if k != "seeds"}, families={})
    t1 = time.time()
    tuned = E.tune(tr, "hgb", seed, cfg)
    tuned["test"], _ = E.pipeline(tr, ca, te, gr, seed, "hgb", tuned["params"], cfg["folds"])
    tuned["cv_auto"] = tuned["test"]["cv_auto"]; tuned["seconds"] = round(time.time() - t1, 1)
    res["current_hgb"] = tuned  # the baseline sits where decide_automation expects the current model
    t2 = time.time()
    wide = E.tune(tr, "hgb_wide", seed, dict(cfg, trials=cfg["wide_trials"]))
    wide["test"], _ = E.pipeline(tr, ca, te, gr, seed, "hgb_wide", wide["params"], cfg["folds"])
    wide["cv_auto"] = wide["test"]["cv_auto"]; wide["seconds"] = round(time.time() - t2, 1)
    res["families"]["wide50"] = wide
    t3 = time.time()
    m100 = E.tune(more, "hgb", seed, cfg)
    m100["test"], _ = E.pipeline(more, ca, te, gr, seed, "hgb", m100["params"], cfg["folds"], cv_cases=base_cases)
    m100["cv_auto"] = m100["test"]["cv_auto"]; m100["seconds"] = round(time.time() - t3, 1)
    res["families"]["tuned100"] = m100
    res["seconds"] = round(time.time() - t0, 1)
    g = lambda d: d["cv_auto"]["0.001"]["automation"]  # noqa: E731
    print(f"seed {seed}: cv auto@0.1% tuned50 {g(tuned):.3f} wide50 {g(wide):.3f} tuned100 {g(m100):.3f} | test@0.1% "
          f"{tuned['test']['alphas']['0.001']['automation']:.3f} {wide['test']['alphas']['0.001']['automation']:.3f} "
          f"{m100['test']['alphas']['0.001']['automation']:.3f} ({res['seconds']}s)", flush=True)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:02d}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def decide(results) -> dict:
    per = {arm: E.decide_automation(results, [arm], alpha=ALPHA) for arm in ARMS}  # one family -> level = ALPHA
    passed = [a for a in ARMS if per[a]["promote"]]
    chosen = max(passed, key=lambda a: per[a]["table"][a]["auto_mean"]) if passed else "tuned50"
    return dict(alpha=ALPHA, looks=LOOKS, baseline="tuned50", per_arm=per, passed=passed, chosen=chosen)


def summarise(results) -> dict:
    from scipy import stats
    S = dict(decision=decide(results), seeds=len(results), test={})
    arms = [("tuned50", lambda r: r["current_hgb"]["test"])] + [(a, (lambda a: lambda r: r["families"][a]["test"])(a))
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
    return S


def report(S):
    d = S["decision"]
    for arm in ARMS:
        x = d["per_arm"][arm]
        print(f"{arm}: CV auto@0.1% tuned50 {x['table']['current']['auto_mean']:.4f} vs {x['table'][arm]['auto_mean']:.4f}, "
              f"p = {x['p_value']:.4g} (level {ALPHA:.5f}), eligible {bool(x['eligible'])}, "
              f"{'PASSES' if x['promote'] else 'does not pass'}", flush=True)
    print(f"decision: {d['chosen']}", flush=True)
    print("test:", json.dumps(S["test"], default=float), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/hgb_v2")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed-from", type=int, default=None)
    ap.add_argument("--seed-to", type=int, default=None, help="exclusive")
    ap.add_argument("--seeds", type=int, nargs="*", help="only these seeds (timing check); no summary")
    ap.add_argument("--merge", action="store_true", help="summarise every seed file already in <out>/seeds")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        results = [json.loads(f.read_text()) for f in sorted((out / "seeds").glob("seed_*.json"))]
        S = summarise(results); S["smoke"] = False
        (out / "hgb_v2_summary.json").write_text(json.dumps(S, indent=1, default=float))
        report(S)
        return
    cfg = dict(SMOKE if a.smoke else CFG)
    if a.seeds:
        cfg["seeds"] = a.seeds
    elif a.seed_from is not None:
        cfg["seeds"] = [s for s in cfg["seeds"] if a.seed_from <= s < (a.seed_to if a.seed_to is not None else 10**9)]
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
    (out / "hgb_v2_summary.json").write_text(json.dumps(S, indent=1, default=float))
    report(S)


if __name__ == "__main__":
    main()
