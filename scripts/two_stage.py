"""Item 8, round 2: two-stage scorer vs the current one-stage HGB (both with the current HGB configuration).

Stage 1 = the current scorer (FEATURES). Stage 2 = HGB on FEATURES + stage-1 context: the stage-1 score of the pair, its
margin over the best other candidate of the same PR row / 2B entry, its margin over the best same-supplier same-amount
sibling (both sides), and its rank on both sides. Aimed at sibling collisions: a margin over the best sibling uses the
model's own score, which a single-stage feature cannot.

No in-sample stage-1 scores anywhere:
  - stage 2 is trained on CROSS-FITTED stage-1 scores (month-level K-fold within the training months);
  - calibration, grid, certification and test months get stage-1 scores from a stage-1 model fitted on all training months
    (those months are never in stage-1 training);
  - the out-of-fold training scores that feed calibration and the CV selection metric are NESTED: for each outer fold the
    whole two-stage fit (including its own stage-1 cross-fitting) uses only the other training months.
Decision rule and the fresh seeds were fixed in NOTES.md ("Item 8 round 2 ... FIXED BEFORE THE RUN") before this ran: the
pre-registered rule (`e2e.decide_automation`, one comparison, adopt only if one-sided paired p < 0.05).
Tests: the e2e run's test months and NEW fresh months, generator seeds 6_400_000 + 1000*seed + k (k < 20).
Usage: python scripts/two_stage.py --out results/two_stage [--smoke] [--workers 4]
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
import feature_ext as FE  # noqa: E402
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.features import FEATURES, _key, _other_max  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.models import HGB_CURRENT, Scorer  # noqa: E402

FRESH2_BASE = 6_400_000
S1_FEATS = ["s1", "s1_margin_row", "s1_margin_col", "s1_sib_margin", "s1_sib_margin_pr", "s1_rank_row", "s1_rank_col"]
STAGE2 = FEATURES + S1_FEATS
CAND = "two_stage"


def add_s1(pr: pd.DataFrame, b2b: pd.DataFrame, f: pd.DataFrame, s1: np.ndarray) -> pd.DataFrame:
    """Copy of the pair frame with stage-1 context columns."""
    g = f.copy()
    g["s1"] = np.asarray(s1, dtype=float)
    if len(g) == 0:
        for c in S1_FEATS[1:]:
            g[c] = np.zeros(0)
        return g
    g["_kb"] = _key(b2b).to_numpy()[g["j"].to_numpy()]; g["_kp"] = _key(pr).to_numpy()[g["i"].to_numpy()]
    for name, keys in [("s1_margin_row", ["i"]), ("s1_margin_col", ["j"]), ("s1_sib_margin", ["i", "_kb"]),
                       ("s1_sib_margin_pr", ["j", "_kp"])]:
        n, other = _other_max(g, keys, "s1")
        g[name] = np.where(n > 1, g["s1"].to_numpy() - other, 1.0)
    g["s1_rank_row"] = g.groupby("i")["s1"].rank(ascending=False, method="min").to_numpy()
    g["s1_rank_col"] = g.groupby("j")["s1"].rank(ascending=False, method="min").to_numpy()
    del g["_kb"], g["_kp"]
    return g


def _fit(items, feats, seed):
    return Scorer(seed, feats, "hgb", HGB_CURRENT).fit(pd.concat([f for *_, f in items], ignore_index=True))


def _pred(sc, f):
    return sc.predict(f) if len(f) else np.zeros(0)


def s1_crossfit(items, seed, folds=5) -> list[np.ndarray]:
    """Cross-fitted stage-1 pair scores: each month is scored by a stage-1 model that never saw it."""
    folds = min(folds, len(items))
    ids = np.arange(len(items)); np.random.default_rng(seed + 11).shuffle(ids)
    out = [None] * len(items)
    for part in np.array_split(ids, folds):
        hold = set(part.tolist())
        sc = _fit([items[i] for i in ids if i not in hold], FEATURES, seed)
        for i in part:
            out[i] = _pred(sc, items[i][3])
    return out


class TwoStage:
    def fit(self, tr, seed):
        self.s1 = _fit(tr, FEATURES, seed)
        aug = [(c, pr, b2b, add_s1(pr, b2b, f, s)) for (c, pr, b2b, f), s in zip(tr, s1_crossfit(tr, seed))]
        self.s2 = _fit(aug, STAGE2, seed)
        return self

    def transform(self, items):
        """Months outside the training set: stage-1 scores from the stage-1 model fitted on all training months."""
        return [(c, pr, b2b, add_s1(pr, b2b, f, _pred(self.s1, f))) for c, pr, b2b, f in items]


def nested_oof_assign(tr, seed, folds=5):
    """Out-of-fold assignment scores for the training months, with the SAME month split as `ex._oof_assign`; each
    outer fold refits the whole two-stage model (its stage-1 cross-fitting included) on the other months only."""
    ids = np.arange(len(tr)); rng = np.random.default_rng(seed); rng.shuffle(ids)
    A = [None] * len(tr); S = [None] * len(tr)
    for part in np.array_split(ids, folds):
        hold = set(part.tolist())
        m = TwoStage().fit([tr[i] for i in ids if i not in hold], seed)
        for i in part:
            A[i], S[i] = ex._assign(m.transform([tr[i]]), m.s2)
    return np.concatenate(A), np.concatenate(S)


def evaluate_two_stage(tr, ca, gr, tests, seed, folds) -> dict:
    tr_pr, ca_pr, gr_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(gr)
    tr_a, tr_raw = nested_oof_assign(tr, seed)
    m = TwoStage().fit(tr, seed)
    ca_a, ca_raw = ex._assign(m.transform(ca), m.s2); gr_a, gr_raw = ex._assign(m.transform(gr), m.s2)
    calib, _ = E.choose_calibration(tr_pr, tr_a, tr_raw, seed, folds)
    res = dict(calibration=calib, cv_auto=E.cv_certified(tr_pr, tr_a, tr_raw, seed), tests={})
    layer = ex.RiskLayer(tr_pr, tr_a, tr_raw, calib=calib).grid_from(gr_pr, gr_a, gr_raw)
    scored = {}
    for name, te in tests.items():
        te2 = m.transform(te)
        scored[name] = (te2, ex._concat_pr(te2), *ex._assign(te2, m.s2))
    for alpha in E.ALPHAS:
        lam = layer.certify(ca_pr, ca_a, ca_raw, alpha)
        for name, (te, te_pr, te_a, te_raw) in scored.items():
            clr = layer.decide(te_pr, te_a, te_raw); mm = metrics(te_pr, te_a, clr)
            res["tests"].setdefault(name, {})[str(alpha)] = dict(
                threshold=float(lam), certified=bool(np.isfinite(lam)), automation=mm["automation"], fcr=mm["fcr"],
                cleared=mm["cleared"], false_clear=mm["false_clear"], false_kinds=FE.false_kinds(te, te_pr, te_a, clr))
    return res


def run_seed(args) -> dict:
    seed, cfg, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    t0 = time.time()
    tr, ca, te, gr = E.months(cfg, seed)
    fresh = ex._featurize(make_cases("tg", cfg["n_te"], FRESH2_BASE + 1000 * seed, cfg["noise"]))
    tests = {"old_test": te, "fresh2_test": fresh}
    res = dict(seed=seed, fresh_seeds=[FRESH2_BASE + 1000 * seed, FRESH2_BASE + 1000 * seed + cfg["n_te"] - 1])
    res["current"] = FE.evaluate(tr, ca, gr, tests, seed, FEATURES, cfg["folds"])
    res[CAND] = evaluate_two_stage(tr, ca, gr, tests, seed, cfg["folds"])
    for arm in ("current", CAND):
        t = res[arm]["tests"]
        print(f"seed {seed} {arm}: cv auto@0.1% {res[arm]['cv_auto']['0.001']['automation']:.3f} | test@0.1% old "
              f"{t['old_test']['0.001']['automation']:.3f} fresh2 {t['fresh2_test']['0.001']['automation']:.3f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:02d}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/two_stage")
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
    S = FE.summarise(results, cand=CAND, tests=("old_test", "fresh2_test"))
    S.update(smoke=a.smoke, fresh2_test_base=FRESH2_BASE); S.pop("fresh_test_base", None)
    (out / "two_stage_summary.json").write_text(json.dumps(S, indent=1, default=float))
    d = S["decision"]
    print(f"decision: two-stage {'ADOPTED' if d['promote'] else 'not adopted'} (CV auto@0.1% current "
          f"{d['table']['current']['auto_mean']:.4f} vs two-stage {d['table'][CAND]['auto_mean']:.4f}, "
          f"p = {d['p_value']:.4g}, level {d['level']}, eligible {d['eligible']})", flush=True)
    for test in ("old_test", "fresh2_test"):
        r = S["tests"][test]["0.001"]
        print(f"{test} @0.1%: automation {r['automation']}; false clears current {r['current']['false_clear']} "
              f"{r['current']['false_kinds']} two-stage {r[CAND]['false_clear']} {r[CAND]['false_kinds']}", flush=True)


if __name__ == "__main__":
    main()
