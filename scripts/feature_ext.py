"""Item 8: extended feature set (FEATURES + EXTRA_FEATURES) vs the current one, both with the current HGB configuration.

Decision rule and the fresh test seeds were fixed in NOTES.md ("Item 8 ... FIXED BEFORE THE RUN") before this ran:
  - selection: the pre-registered rule (`e2e.decide_automation`): CV certified automation at alpha = 0.1% on the
    TRAINING months; eligible only if CV false-clearance stays within target at 0.1% and 1%; adopted only if a one-sided
    paired t-test across the 10 seeds gives p < 0.05 (one comparison, so no Bonferroni split)
  - test, reported for both feature sets whatever the decision: (a) the e2e run's own test months (base 2_200_000),
    (b) FRESH test months from generator seeds 6_100_000 + 1000*seed + k (k < 20), never generated before
Months per seed are the e2e run's (25 training, 20 calibration, 10 unlabelled grid), so the 'current' arm on the old test
months must reproduce the e2e run's current-HGB numbers (checked after the run).
Usage: python scripts/feature_ext.py --out results/feature_ext [--smoke] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e2e as E  # noqa: E402
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.features import EXTRA_FEATURES, FEATURES  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import PairScorer  # noqa: E402
from gstrecon.models import HGB_CURRENT, Scorer, scorer_factory  # noqa: E402

FRESH_TEST_BASE = 6_100_000
SETS = {"current": FEATURES, "extended": FEATURES + EXTRA_FEATURES}


def _sib_key(df, idx):
    return df.supplier_gstin.astype(str).to_numpy()[idx] + "|" + df.taxable.round(0).astype(str).to_numpy()[idx]


def false_kinds(items, te_pr, a, clr) -> dict:
    """False clearances split into: sibling collision (cleared against a same-supplier, same-amount sibling of the true
    partner), other wrong partner, and cleared although no partner exists (by generator kind)."""
    out = dict(sibling=0, other_wrong=0); off = 0
    true = te_pr["true_2b"].to_numpy()
    for c, pr, b2b, _ in items:
        n = len(pr); t, aa, cc = true[off:off + n], a[off:off + n], clr[off:off + n]
        wrong = cc & (t >= 0) & (aa >= 0) & (aa != t)
        if wrong.any():
            same = _sib_key(b2b, aa[wrong]) == _sib_key(b2b, t[wrong])
            out["sibling"] += int(same.sum()); out["other_wrong"] += int((~same).sum())
        for k in pr["kind"].to_numpy()[cc & (t < 0)]:
            out["no_partner_" + str(k)] = out.get("no_partner_" + str(k), 0) + 1
        off += n
    return out


def evaluate(tr, ca, gr, tests, seed, feats, folds) -> dict:
    ex.PairScorer = scorer_factory("hgb", HGB_CURRENT)
    try:
        ftr = pd.concat([f for *_, f in tr], ignore_index=True)
        tr_pr, ca_pr, gr_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(gr)
        tr_a, tr_raw = ex._oof_assign(tr, seed, features=feats)
        sc = Scorer(seed, feats, "hgb", HGB_CURRENT).fit(ftr)
        ca_a, ca_raw = ex._assign(ca, sc); gr_a, gr_raw = ex._assign(gr, sc)
        calib, _ = E.choose_calibration(tr_pr, tr_a, tr_raw, seed, folds)
        res = dict(calibration=calib, cv_auto=E.cv_certified(tr_pr, tr_a, tr_raw, seed), tests={})
        layer = ex.RiskLayer(tr_pr, tr_a, tr_raw, calib=calib).grid_from(gr_pr, gr_a, gr_raw)
        scored = {name: (te, ex._concat_pr(te), *ex._assign(te, sc)) for name, te in tests.items()}
        for alpha in E.ALPHAS:
            lam = layer.certify(ca_pr, ca_a, ca_raw, alpha)
            for name, (te, te_pr, te_a, te_raw) in scored.items():
                clr = layer.decide(te_pr, te_a, te_raw); m = metrics(te_pr, te_a, clr)
                res["tests"].setdefault(name, {})[str(alpha)] = dict(
                    threshold=float(lam), certified=bool(np.isfinite(lam)), automation=m["automation"], fcr=m["fcr"],
                    cleared=m["cleared"], false_clear=m["false_clear"], false_kinds=false_kinds(te, te_pr, te_a, clr))
        return res
    finally:
        ex.PairScorer = PairScorer


def run_seed(args) -> dict:
    seed, cfg, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    t0 = time.time()
    tr, ca, te, gr = E.months(cfg, seed)
    fresh = ex._featurize(make_cases("tf", cfg["n_te"], FRESH_TEST_BASE + 1000 * seed, cfg["noise"]))
    res = dict(seed=seed, fresh_seeds=[FRESH_TEST_BASE + 1000 * seed, FRESH_TEST_BASE + 1000 * seed + cfg["n_te"] - 1])
    for name, feats in SETS.items():
        res[name] = evaluate(tr, ca, gr, {"old_test": te, "fresh_test": fresh}, seed, feats, cfg["folds"])
        t = res[name]["tests"]
        print(f"seed {seed} {name}: cv auto@0.1% {res[name]['cv_auto']['0.001']['automation']:.3f} | test@0.1% old "
              f"{t['old_test']['0.001']['automation']:.3f} fresh {t['fresh_test']['0.001']['automation']:.3f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:02d}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def paired(results, test, alpha, key="automation", cand="extended") -> dict:
    from scipy import stats
    c = np.array([r["current"]["tests"][test][alpha][key] for r in results])
    e = np.array([r[cand]["tests"][test][alpha][key] for r in results])
    p = float(stats.ttest_rel(e, c).pvalue) if len(results) > 1 and np.any(e != c) else 1.0
    return {"current": float(c.mean()), cand: float(e.mean()), "diff": float((e - c).mean()), "p_two_sided": p}


def summarise(results, cand="extended", tests=("old_test", "fresh_test")) -> dict:
    # shape the results for the pre-registered rule: 'current' = current_hgb, 'extended' = the one candidate
    shaped = [dict(current_hgb=dict(cv_auto=r["current"]["cv_auto"]), families={cand: dict(cv_auto=r[cand]["cv_auto"])})
              for r in results]
    S = dict(decision=E.decide_automation(shaped, [cand]), seeds=len(results), fresh_test_base=FRESH_TEST_BASE, tests={})
    for test in tests:
        S["tests"][test] = {}
        for a in map(str, E.ALPHAS):
            row = dict(automation=paired(results, test, a, cand=cand), fcr=paired(results, test, a, "fcr", cand=cand))
            for arm in ("current", cand):
                rs = [r[arm]["tests"][test][a] for r in results]
                row[arm] = dict(certified=int(sum(x["certified"] for x in rs)),
                                over_target=int(sum(x["fcr"] > float(a) for x in rs)),
                                false_clear=int(sum(x["false_clear"] for x in rs)), false_kinds={})
                for x in rs:
                    for k, v in x["false_kinds"].items():
                        row[arm]["false_kinds"][k] = row[arm]["false_kinds"].get(k, 0) + v
            S["tests"][test][a] = row
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/feature_ext")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = dict(E.SMOKE if a.smoke else E.CFG)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, cfg, str(out)) for s in cfg["seeds"]]
    if a.workers <= 1:
        results = [run_seed(j) for j in jobs]
    else:
        from multiprocessing import Pool
        with Pool(min(a.workers, len(jobs))) as pool:
            results = sorted(pool.map(run_seed, jobs, chunksize=1), key=lambda r: r["seed"])
    S = summarise(results); S["smoke"] = a.smoke
    (out / "feature_ext_summary.json").write_text(json.dumps(S, indent=1, default=float))
    d = S["decision"]
    print(f"decision: extended {'ADOPTED' if d['promote'] else 'not adopted'} (CV auto@0.1% current "
          f"{d['table']['current']['auto_mean']:.4f} vs extended {d['table']['extended']['auto_mean']:.4f}, "
          f"p = {d['p_value']:.4g}, level {d['level']}, eligible {d['eligible']})", flush=True)
    for test in ["old_test", "fresh_test"]:
        r = S["tests"][test]["0.001"]
        print(f"{test} @0.1%: automation {r['automation']}; false clears current {r['current']['false_clear']} "
              f"{r['current']['false_kinds']} extended {r['extended']['false_clear']} {r['extended']['false_kinds']}", flush=True)


if __name__ == "__main__":
    main()
