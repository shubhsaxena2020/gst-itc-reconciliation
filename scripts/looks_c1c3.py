"""Looks 14 (C1) and 15 (C3), approved by Shubh on 30 Nov 2026. Rules fixed in NOTES.md ("Looks 14 and 15 ... FIXED
BEFORE THE RUN") and paper/NEXT-LOOK-PROPOSALS.md section C before any kernel was pushed.

Look 14, C1: one shipped-configuration HGB per seed (models/thresholds.json parameters, FEATURES, Platt, delta 0.1),
  certified with the shipped 1.5x start ("shipped") and with the capped start 3x / 0.7 ("c1"). Only certification
  differs. Months: base 13_000_000 + 1000*seed (training +0, k < 50; calibration +300, k < 20; test +600, k < 20;
  grid +900, k < 10), seeds 0..105.
Look 15, C3: two HGBs per seed, both certified with C1's capped start: FEATURES ("base") against FEATURES +
  EXTRA_FEATURES + the 27 round-5 features ("c3", scripts/cv_explore_r2.ARMS["all_ext"]). Months: base 14_000_000,
  same offsets, seeds 0..79.
Decision metric (both): e2e.cv_certified's split procedure on the out-of-fold training scores at alpha = 0.1%
  (cv_explore.cv_metric); secondary: the same with 20 calibration months. Test months are reported for both arms.

Usage: python scripts/looks_c1c3.py --look 14 --out results/look14 [--seed-from 0 --seed-to 53] [--workers 4] [--smoke]
       python scripts/looks_c1c3.py --look 14 --out results/look14 --merge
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
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import one_to_one  # noqa: E402
from gstrecon.models import make_clf  # noqa: E402
from cv_explore import SHIPPED, cv_metric  # noqa: E402
import cv_explore_r2 as r2  # noqa: E402

CAP = dict(start_factor=3.0, start_cap=0.7)
LOOKS = {14: dict(name="C1", base=13_000_000, n_seeds=106, looks=14, arms={"shipped": "base", "c1": "base"},
                  policy={"shipped": {}, "c1": CAP}),
         15: dict(name="C3", base=14_000_000, n_seeds=80, looks=15, arms={"base": "base", "c3": "all_ext"},
                  policy={"base": CAP, "c3": CAP})}
SIZES = dict(n_tr=50, n_ca=20, n_te=20, n_gr=10, noise="high")
SMOKE = dict(n_tr=6, n_ca=4, n_te=3, n_gr=2, noise="high")
TEST_ALPHAS = [0.01, 0.005, 0.001]
CV_ALPHAS = ["0.001", "0.01"]


def months(look, seed, sz):
    b = LOOKS[look]["base"] + 1000 * seed
    fz = r2.featurize if look == 15 else ex._featurize
    mk = lambda p, n, o: fz(make_cases(p, n, b + o, sz["noise"]))  # noqa: E731
    return mk("tr", sz["n_tr"], 0), mk("ca", sz["n_ca"], 300), mk("te", sz["n_te"], 600), mk("gr", sz["n_gr"], 900)


def assign(items, clf, cols):
    A, S = [], []
    for c, pr, b2b, f in items:
        if len(f) == 0:
            A.append(np.full(len(pr), -1)); S.append(np.zeros(len(pr))); continue
        a, s = one_to_one(f, clf.predict_proba(f[cols].to_numpy(float))[:, 1], len(pr), len(b2b))
        A.append(a); S.append(s)
    return np.concatenate(A), np.concatenate(S)


def run_seed(args) -> dict:
    look, seed, sz, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    L = LOOKS[look]; t0 = time.time()
    tr, ca, te, gr = months(look, seed, sz)
    tr_pr, ca_pr, te_pr, gr_pr = (ex._concat_pr(x) for x in (tr, ca, te, gr))
    feats = sorted(set(L["arms"].values()))
    S = r2.oof(tr, seed, feats)  # out-of-fold scores on the same 5 month-folds as every earlier study
    res = dict(look=look, seed=seed, sizes=sz, rows=dict(train=len(tr_pr), test=len(te_pr)), cv={}, cv20={}, test={})
    if look == 14:  # the shipped arm's metric must equal the pre-registered selection metric
        import e2e
        ref = e2e.cv_certified(tr_pr, *S["base"], seed)
    full = {}
    for fs in feats:
        cols = r2.ARMS[fs]
        ftr = pd.concat([f for *_, f in tr], ignore_index=True)
        clf = make_clf("hgb", SHIPPED, seed).fit(ftr[cols].to_numpy(float), ftr["y"].to_numpy())
        full[fs] = tuple(assign(x, clf, cols) for x in (ca, te, gr))
    for arm, fs in L["arms"].items():
        a, s = S[fs]; pol = L["policy"][arm]
        res["cv"][arm] = cv_metric(tr_pr, a, s, seed, **pol)
        res["cv20"][arm] = cv_metric(tr_pr, a, s, seed, cal_months=20, **pol)
        (ca_a, ca_s), (te_a, te_s), (gr_a, gr_s) = full[fs]
        layer = ex.RiskLayer(tr_pr, a, s, calib="platt").grid_from(gr_pr, gr_a, gr_s)
        res["test"][arm] = {}
        for al in TEST_ALPHAS:
            lam = layer.certify(ca_pr, ca_a, ca_s, al, **pol)
            m = metrics(te_pr, te_a, layer.decide(te_pr, te_a, te_s))
            res["test"][arm][str(al)] = dict(threshold=float(lam), certified=bool(np.isfinite(lam)),
                                             automation=m["automation"], fcr=m["fcr"], cleared=m["cleared"],
                                             false_clear=m["false_clear"], value_fcr=m["value_fcr"])
    if look == 14:
        for al in CV_ALPHAS:
            assert abs(ref[al]["automation"] - res["cv"]["shipped"][al]["automation"]) < 1e-12, al
    res["seconds"] = round(time.time() - t0, 1)
    arms = list(L["arms"])
    print(f"look {look} seed {seed}: cv@0.1% " + " ".join(f"{k} {res['cv'][k]['0.001']['automation']:.4f}" for k in arms)
          + " | test@0.1% " + " ".join(f"{k} {res['test'][k]['0.001']['automation']:.4f}" for k in arms)
          + f" ({res['seconds']}s)", flush=True)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:03d}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def decide(results, look) -> dict:
    """The rule fixed in NOTES before the run. Candidate = the second arm; reference = the first."""
    from scipy.stats import t as tdist
    L = LOOKS[look]; ref, cand = list(L["arms"]); bar = 0.05 / L["looks"]
    g = lambda k, arm, al, f: np.array([r[k][arm][al][f] for r in results])  # noqa: E731
    d = g("cv", cand, "0.001", "automation") - g("cv", ref, "0.001", "automation")
    n = len(d); sd = d.std(ddof=1)
    tstat = d.mean() / (sd / np.sqrt(n)) if sd > 0 else (np.inf if d.mean() > 0 else 0.0)
    p = float(tdist.sf(tstat, n - 1)) if np.isfinite(tstat) else (0.0 if d.mean() > 0 else 1.0)
    elig = {f"cv_fcr_{al}_within_target": bool(g("cv", cand, al, "fcr").mean() <= float(al)) for al in CV_ALPHAS}
    over_c, over_r = g("cv", cand, "0.001", "over").mean(), g("cv", ref, "0.001", "over").mean()
    elig["over_target_0.001_within_2.5_points"] = bool(over_c - over_r <= 0.025)
    if look == 15:
        elig["cv_fcr_0.01_within_0.02_points"] = bool(g("cv", cand, "0.01", "fcr").mean()
                                                       - g("cv", ref, "0.01", "fcr").mean() <= 0.0002)
    passes = bool(p < bar and all(elig.values()))
    test = {}
    for al in map(str, TEST_ALPHAS):
        row = {}
        for arm in (ref, cand):
            row[arm] = dict(automation=float(g("test", arm, al, "automation").mean()),
                            fcr=float(g("test", arm, al, "fcr").mean()),
                            false_clear=int(g("test", arm, al, "false_clear").sum()),
                            cleared=int(g("test", arm, al, "cleared").sum()),
                            certified=int(g("test", arm, al, "certified").sum()),
                            runs_over_target=int((g("test", arm, al, "fcr") > float(al)).sum()))
        test[al] = row
    # Shubh's added veto (30 Nov, fixed before the run): adopt only if, on the held-out test months, the candidate's mean
    # automation is not lower and its mean false-clearance rate is not higher than the reference's, at every target.
    veto = {al: dict(automation_not_lower=test[al][cand]["automation"] >= test[al][ref]["automation"],
                     fcr_not_higher=test[al][cand]["fcr"] <= test[al][ref]["fcr"]) for al in test}
    no_harm = all(v for x in veto.values() for v in x.values())
    d20 = g("cv20", cand, "0.001", "automation") - g("cv20", ref, "0.001", "automation")
    return dict(look=look, candidate=L["name"], seeds=n, bar=bar,
                cv_0001={ref: float(g("cv", ref, "0.001", "automation").mean()),
                         cand: float(g("cv", cand, "0.001", "automation").mean())},
                gain=float(d.mean()), gain_sd=float(sd), d=float(d.mean() / sd) if sd > 0 else None,
                ahead=int((d > 0).sum()), tied=int((d == 0).sum()), p_one_sided=p, eligibility=elig,
                passes_rule=passes, cv20_gain=float(d20.mean()), cv20_d=float(d20.mean() / d20.std(ddof=1)) if d20.std(ddof=1) > 0 else None,
                cv_fcr={arm: {al: float(g("cv", arm, al, "fcr").mean()) for al in CV_ALPHAS} for arm in (ref, cand)},
                cv_over_0001={ref: float(over_r), cand: float(over_c)},
                test=test, no_harm_veto=veto, no_harm=no_harm, adopt=bool(passes and no_harm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", type=int, choices=[14, 15], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-from", type=int, default=0)
    ap.add_argument("--seed-to", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--timing", action="store_true", help="seed 999 (outside the look's seeds) at full size")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        res = [json.loads(p.read_text()) for p in sorted((out / "seeds").glob("seed_*.json"))]
        want = LOOKS[a.look]["n_seeds"]
        assert sorted(r["seed"] for r in res) == list(range(want)), f"need seeds 0..{want - 1}, have {len(res)}"
        dec = decide(res, a.look)
        (out / "decision.json").write_text(json.dumps(dec, indent=1))
        print(json.dumps(dec, indent=1))
        return
    sz = SMOKE if a.smoke else SIZES
    hi = a.seed_to if a.seed_to is not None else LOOKS[a.look]["n_seeds"]
    seeds = [999] if a.smoke or a.timing else list(range(a.seed_from, hi))
    jobs = [(a.look, s, sz, str(out)) for s in seeds if not (out / "seeds" / f"seed_{s:03d}.json").exists()]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            list(pool.imap_unordered(run_seed, jobs))
    else:
        for j in jobs:
            run_seed(j)


if __name__ == "__main__":
    main()
