"""Re-decide an e2e run with the selection rule fixed on 28 Nov 2026 (~01:45 IST) and, if asked, re-export.

Primary rule: cross-validated certified automation at alpha 0.1% on training months (e2e.decide_automation).
Diagnostic: fresh-split CV log-loss with Bonferroni (e2e.decide).

The first full e2e run (kernel v2) compared tuned families by Optuna's best CV value, which is a minimum over trials
and therefore optimistic, against the untuned current HGB, without correcting for picking the best of several
families. This script re-scores every family's chosen configuration and the current HGB on a month split that tuning
never saw, re-decides with `e2e.decide` (Bonferroni), and with --export retrains and exports the decided model.

Usage: python scripts/e2e_rescore.py --seeds-dir results/e2e/seeds --out results/e2e_rescore [--export] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import e2e  # noqa: E402  (scripts/ is on sys.path when run as a script)


def oof_cv_auto(tr, family, params, seed) -> dict:
    """CV certified automation from the family's out-of-fold scores on the training months (same as in e2e.pipeline)."""
    import gstrecon.experiment as ex
    from gstrecon.matchers import PairScorer
    ex.PairScorer = e2e.scorer_factory(family, params)
    try:
        tr_pr = ex._concat_pr(tr); tr_a, tr_raw = ex._oof_assign(tr, seed)
        return e2e.cv_certified(tr_pr, tr_a, tr_raw, seed)
    finally:
        ex.PairScorer = PairScorer


def rescore_seed(args) -> dict:
    r, cfg = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    seed = r["seed"]
    tr, _, _, _ = e2e.months(cfg, seed)
    r = json.loads(json.dumps(r))
    r["current_hgb"]["cv_fresh"] = e2e.cv_logloss(tr, "hgb", r["current_hgb"]["params"], seed, cfg["folds"],
                                                  fold_seed=seed + e2e.FRESH)
    r["current_hgb"]["cv_auto"] = oof_cv_auto(tr, "hgb", r["current_hgb"]["params"], seed)
    for fam, v in r["families"].items():
        v["cv_fresh"] = e2e.cv_logloss(tr, fam, v["params"], seed, cfg["folds"], fold_seed=seed + e2e.FRESH)
        v["cv_auto"] = oof_cv_auto(tr, fam, v["params"], seed)
    print(f"seed {seed} rescored", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-dir", default="results/e2e/seeds")
    ap.add_argument("--out", default="results/e2e_rescore")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    runs = [json.loads(f.read_text()) for f in sorted(Path(a.seeds_dir).glob("seed_*.json"))]
    cfg = dict(e2e.CFG, **{k: v for k, v in runs[0]["cfg"].items() if k in e2e.CFG}, full=True)
    fams = list(runs[0]["families"])
    from multiprocessing import Pool
    with Pool(min(a.workers, len(runs))) as pool:
        res = sorted(pool.map(rescore_seed, [(r, cfg) for r in runs], chunksize=1), key=lambda r: r["seed"])
    out = Path(a.out); (out / "seeds").mkdir(parents=True, exist_ok=True)
    for r in res:
        (out / "seeds" / f"seed_{r['seed']:02d}.json").write_text(json.dumps(r, indent=1, default=float))
    decision = e2e.decide_automation(res, fams)            # primary rule (fixed before the main run's test numbers)
    decision["logloss_diagnostic"] = e2e.decide(res, fams)  # fresh-split log-loss + Bonferroni, diagnostic only
    summary = e2e.summarise(res, fams)
    print("decision:", json.dumps(decision), flush=True)
    doc = dict(cfg=cfg, families=fams, decision=decision, summary=summary, rescored=True)
    if a.export:
        exp = e2e.export(decision, res, cfg, fams, out)
        e2e.model_card(decision, summary, exp, out)
        doc.update(export={k: v for k, v in exp.items() if k != "tuning"}, export_tuning=exp["tuning"])
    (out / "e2e_summary.json").write_text(json.dumps(doc, indent=1, default=float))
    print("RESCORE DONE", json.dumps(dict(winner=decision["winner"], promote=decision["promote"], p=decision["p_value"])), flush=True)


if __name__ == "__main__":
    main()
