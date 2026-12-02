"""CV-only exploration of model and policy ideas (29 Nov 2026). Spends NO test look.

Each seed generates ONLY training months (high noise, base 10_000_000 + 1000*seed, k < 50; calibration, test and grid
months are never generated). Every arm is scored on out-of-fold predictions over the same 5 month-folds, and judged
by the pre-registered selection metric's procedure (`e2e.cv_certified`: certify on one half of the months, measure on
the other, 5 repeats x both directions) at alpha = 0.1% and 1%. Results are exploration: anything promising must still
pass a pre-registered look on fresh months before it is adopted (paper/NEXT-LOOK-PROPOSALS.md).

Arms (baseline = the shipped model: HGB with the tool's exported parameters, models/thresholds.json):
  base      shipped HGB, plain policy
  strat     same scores; thresholds certified separately for two strata fixed in advance (supplier has one entry in the
            month vs more, by PAN), each at alpha with delta/2 (union bound keeps the joint guarantee at 1 - delta)
  margin    same model; confidence = p * (1 - best competing score for the same register row or GSTR-2B line)
  lgbm      LightGBM (median of the 60 per-seed tuned configurations of the confirmatory study), plain policy
  ens       mean of the base HGB and LightGBM probabilities, then the one-to-one assignment
  mono      shipped HGB + monotone constraints (models.monotone_cst)
  inter     shipped HGB + interaction constraints: features in 5 groups, only pairs of groups may interact
  ext       shipped HGB on FEATURES + EXTRA_FEATURES
Calibration is not an arm: any strictly monotone calibrator leaves the plain and stratified policies' clearances
unchanged (shown in the HGB-50 study for Platt, beta and raw scores).

Usage: python scripts/cv_explore.py --out results/cv_explore [--seed-from 0 --seed-to 20] [--workers 4] [--smoke]
       python scripts/cv_explore.py --out results/cv_explore --merge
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
from gstrecon.features import EXTRA_FEATURES, FEATURES  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import one_to_one  # noqa: E402
from gstrecon.models import make_clf, monotone_cst  # noqa: E402
from gstrecon.risk import coverage_grid, ltt_threshold  # noqa: E402
DELTA = ex.DELTA

BASE, N_TR, NOISE, FOLDS = 10_000_000, 50, "high", 5
N_SEEDS = 80  # seeds 0..39 exploration, 40..79 replication of the chosen rule; seed 999 (10_999_000..) is for timing and unit checks
SHIPPED = json.loads((ROOT / "models" / "thresholds.json").read_text())["params"]
LGBM = dict(n_estimators=322, learning_rate=0.0523, num_leaves=14, min_child_samples=60, reg_lambda=0.185)
ALPHAS = ["0.001", "0.01"]
ARMS = ["base", "strat", "margin", "lgbm", "ens", "mono", "inter", "ext"]
# policy arms on the base scores (added 29 Nov, after the first kernels were pushed): the certification's first tested
# threshold clears START x (clearances needed with zero errors) of the calibration proposals; the shipped rule is 1.5.
# A later start lets a few early confident errors pass instead of ending the fixed sequence. Uses only sample sizes.
STARTS = {"start2": 2.0, "start3": 3.0, "start4": 4.0}
MODEL_ARMS = ["lgbm", "ens", "mono", "inter", "ext"]
GROUPS = [["gstin_eq", "gstin_fixed_eq", "pan_eq", "gstin_ham", "pr_gstin_ok"],
          ["inv_raw_eq", "inv_norm_eq", "inv_digits_eq", "inv_sim", "inv_jw", "inv_lev", "inv_num_logdiff"],
          ["taxable_absdiff_log", "taxable_reldiff", "itc_absdiff_log", "total_reldiff", "rate_eq", "tax_type_eq", "log_itc"],
          ["doc_eq", "sign_eq", "date_diff", "date_swap_eq"],
          ["n_cand_pr", "n_cand_b2b", "sim_rank", "sim_gap", "amt_rank", "n_same_amount"]]


def interaction_sets(features):
    idx = [[features.index(f) for f in g] for g in GROUPS]
    assert sorted(i for g in idx for i in g) == list(range(len(features))), "groups must cover every feature once"
    return [idx[a] + idx[b] for a in range(len(idx)) for b in range(a + 1, len(idx))]


def models():
    """name -> (features, factory(seed) -> fitted-on-call classifier)."""
    return {
        "base": (FEATURES, lambda s: make_clf("hgb", SHIPPED, s)),
        "lgbm": (FEATURES, lambda s: make_clf("lgbm", LGBM, s)),
        "mono": (FEATURES, lambda s: make_clf("hgb", dict(SHIPPED, monotonic_cst=monotone_cst(FEATURES)), s)),
        "inter": (FEATURES, lambda s: make_clf("hgb", dict(SHIPPED, interaction_cst=interaction_sets(FEATURES)), s)),
        "ext": (FEATURES + EXTRA_FEATURES, lambda s: make_clf("hgb", SHIPPED, s)),
    }


def _best_other(key, other, s, n, partner):
    """Per key value (row i or line j): highest score among its pairs whose other side differs from partner[key]."""
    out = np.zeros(n)
    df = pd.DataFrame(dict(k=key, o=other, s=s)).sort_values("s", ascending=False)
    top = df.groupby("k").head(2)
    for k_, grp in top.groupby("k"):
        rest = grp[grp.o != partner[k_]] if k_ < len(partner) else grp
        out[k_] = rest.s.iloc[0] if len(rest) else 0.0
    return out


def assign_case(f, score, n_pr, n_b2b, competitor=False):
    """One-to-one assignment; with competitor=True also the best competing score of each assigned pair (another
    GSTR-2B line for the same register row, or another register row for the same line)."""
    a, s = one_to_one(f, score, n_pr, n_b2b)
    comp = np.zeros(n_pr)
    if competitor and len(f):
        i, j = f["i"].to_numpy(), f["j"].to_numpy()
        row_best = _best_other(i, j, score, n_pr, a)            # best pair of row i not with a[i]
        owner = np.full(n_b2b, -1); owner[a[a >= 0]] = np.flatnonzero(a >= 0)
        line_best = _best_other(j, i, score, n_b2b, owner)      # best pair of line j not with its assigned row
        got = a >= 0
        comp[got] = np.maximum(row_best[got], line_best[a[got]])
    return a, s, comp


def oof(tr, seed, use):
    """Out-of-fold scores per arm over the same month folds as gstrecon.experiment._oof_assign."""
    M = models()
    ids = np.arange(len(tr)); rng = np.random.default_rng(seed); rng.shuffle(ids)
    parts = np.array_split(ids, FOLDS)
    out = {k: dict(a=[None] * len(tr), s=[None] * len(tr), c=[None] * len(tr)) for k in use + ["ens"]}
    for k in range(FOLDS):
        hold = set(parts[k].tolist())
        fit = pd.concat([tr[i][3] for i in ids if i not in hold], ignore_index=True)
        clf = {m: M[m][1](seed).fit(fit[M[m][0]].to_numpy(float), fit["y"].to_numpy()) for m in use}
        for i in parts[k]:
            c, pr, b2b, f = tr[i]
            P = {m: (clf[m].predict_proba(f[M[m][0]].to_numpy(float))[:, 1] if len(f) else np.zeros(0)) for m in use}
            if "base" in P and "lgbm" in P:
                P["ens"] = (P["base"] + P["lgbm"]) / 2
            for m, p in P.items():
                a, s, comp = assign_case(f, p, len(pr), len(b2b), competitor=(m == "base"))
                out[m]["a"][i], out[m]["s"][i], out[m]["c"][i] = a, s, comp
    return {m: {x: np.concatenate(v[x]) for x in "asc"} for m, v in out.items() if v["a"][0] is not None}


def strata(tr_pr):
    """Fixed in advance: 1 if the supplier (by PAN) has exactly one entry in the month's register, else 0."""
    n = tr_pr.groupby(["case", "pan"])["pan"].transform("size").to_numpy()
    return (n == 1).astype(int)


def cv_metric(tr_pr, a, conf, seed, strat=None, repeats=5, start_factor=1.5, start_cap=None, cal_months=None):
    """e2e.cv_certified's procedure (same splits), optionally with one certified threshold per stratum at delta/2.
    start_factor: the first tested threshold clears start_factor x (clearances needed with zero errors) of the
    calibration proposals (shipped rule 1.5); start_cap: but never more than this coverage, unless the shipped rule
    itself asks for more. cal_months: certify on only the first k months of the calibration half (smaller reviewed
    samples); the evaluation half is unchanged."""
    cases = np.unique(tr_pr["case"].to_numpy()); case = tr_pr["case"].to_numpy()
    groups = [np.ones(len(tr_pr), bool)] if strat is None else [strat == g for g in np.unique(strat)]
    delta = DELTA / len(groups)
    acc = {al: dict(automation=[], fcr=[], certified=[], over=[]) for al in ALPHAS}
    conf = np.where(a >= 0, conf, -np.inf)
    false_all = ~ex._correct(tr_pr, a)
    for r in range(repeats):
        perm = np.random.default_rng(seed * 100 + r).permutation(cases)
        halves = [set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])]
        for cal, ev in [(halves[0], halves[1]), (halves[1], halves[0])]:
            if cal_months:
                cal = set([c for c in perm if c in cal][:cal_months])
            mc, me = np.isin(case, list(cal)), np.isin(case, list(ev))
            for al in ALPHAS:
                alpha = float(al); clear = np.zeros(len(tr_pr), bool); ok = []
                for gm in groups:
                    gc, ge = mc & gm & np.isfinite(conf), me & gm & np.isfinite(conf)
                    if not gc.any() or not ge.any():
                        ok.append(False); continue
                    need = np.log(delta) / np.log(1 - alpha)
                    n_c = max(int(gc.sum()), 1)
                    s0 = start_factor * need / n_c
                    if start_cap is not None:
                        s0 = min(s0, max(start_cap, 1.5 * need / n_c))
                    start = float(min(max(0.30, s0), 1.0))
                    grid = coverage_grid(conf[ge], start=start)  # grid from the other half's scores, labels unused
                    lam = ltt_threshold(conf[gc], false_all[gc].astype(int), alpha, delta, grid)
                    ok.append(bool(np.isfinite(lam)))
                    clear |= ge & (conf >= lam)
                ev_pr = tr_pr[me].reset_index(drop=True)
                m = metrics(ev_pr, a[me], clear[me])
                acc[al]["automation"].append(m["automation"]); acc[al]["fcr"].append(m["fcr"])
                acc[al]["certified"].append(float(np.mean(ok)))
                acc[al]["over"].append(float(m["fcr"] > alpha))  # this split's measured FCR above target
    return {al: {k: float(np.mean(v)) for k, v in d.items()} for al, d in acc.items()}


def run_seed(args) -> dict:
    seed, n_tr, out, base_only = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    t0 = time.time()
    tr = ex._featurize(make_cases("tr", n_tr, BASE + 1000 * seed, NOISE))
    tr_pr = ex._concat_pr(tr)
    t1 = time.time()
    S = oof(tr, seed, ["base"] if base_only else ["base", "lgbm", "mono", "inter", "ext"])
    st = strata(tr_pr)
    res = dict(seed=seed, n_tr=n_tr, rows=len(tr_pr), single_share=float(st.mean()), arms={},
               seconds=dict(generate=round(t1 - t0, 1)))
    b = S["base"]
    res["arms"]["base"] = cv_metric(tr_pr, b["a"], b["s"], seed)
    import e2e  # the explorer's metric must equal the pre-registered one on the plain policy
    ref = e2e.cv_certified(tr_pr, b["a"], b["s"], seed)
    for al in ALPHAS:
        assert abs(ref[al]["automation"] - res["arms"]["base"][al]["automation"]) < 1e-12, (al, ref[al], res["arms"]["base"][al])
    res["arms"]["strat"] = cv_metric(tr_pr, b["a"], b["s"], seed, strat=st)
    res["arms"]["margin"] = cv_metric(tr_pr, b["a"], b["s"] * (1 - b["c"]), seed)
    for name, f in STARTS.items():
        res["arms"][name] = cv_metric(tr_pr, b["a"], b["s"], seed, start_factor=f)
    for m in ([] if base_only else MODEL_ARMS):
        res["arms"][m] = cv_metric(tr_pr, S[m]["a"], S[m]["s"], seed)
    # by-stratum view of the base policy (what drives 'strat')
    res["base_by_stratum"] = {str(g): dict(rows=int((st == g).sum()),
                                           correct_share=float(ex._correct(tr_pr, b["a"])[st == g].mean()))
                              for g in (0, 1)}
    sc = Path(out, "scores"); sc.mkdir(parents=True, exist_ok=True)  # base OOF scores, for policy re-scoring
    extra = {f"{m}_{x}": S[m][x] for m in S if m != "base" for x in "as"}  # model arms' scores, for re-scoring
    np.savez_compressed(sc / f"seed_{seed:03d}.npz", a=b["a"], s=b["s"], c=b["c"], st=st, **extra)
    tr_pr[["case", "true_2b", "kind", "itc", "pan"]].to_pickle(sc / f"seed_{seed:03d}_pr.pkl")
    res["seconds"]["total"] = round(time.time() - t0, 1)
    g = lambda k: res["arms"][k]["0.001"]["automation"]  # noqa: E731
    shown = [k for k in res["arms"]]
    print(f"seed {seed}: cv auto@0.1% " + " ".join(f"{k} {g(k):.3f}" for k in shown) + f" ({res['seconds']['total']}s)",
          flush=True)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:03d}.json").write_text(json.dumps(res, indent=1))
    return res


# policy variants re-scored from saved base scores (round 2, 29 Nov): name -> (confidence, cv_metric kwargs)
POLICIES = {
    "base": ("s", {}), "start2": ("s", dict(start_factor=2.0)), "start2.5": ("s", dict(start_factor=2.5)),
    "start3": ("s", dict(start_factor=3.0)), "start3_cap0.6": ("s", dict(start_factor=3.0, start_cap=0.6)),
    "start3_cap0.7": ("s", dict(start_factor=3.0, start_cap=0.7)), "margin": ("m", {}),
    "margin_start3_cap0.7": ("m", dict(start_factor=3.0, start_cap=0.7)),
}
for k in (20, 15, 10, 5):  # smaller reviewed samples: certify on k months of the calibration half (the tool uses 20)
    POLICIES.update({f"base_c{k}": ("s", dict(cal_months=k)), f"start3_c{k}": ("s", dict(start_factor=3.0, cal_months=k)),
                     f"start3_cap0.7_c{k}": ("s", dict(start_factor=3.0, start_cap=0.7, cal_months=k)),
                     f"start3_cap0.6_c{k}": ("s", dict(start_factor=3.0, start_cap=0.6, cal_months=k)),
                     f"start2_c{k}": ("s", dict(start_factor=2.0, cal_months=k))})


MODEL_POLICIES = {"start1.5": {}, "start3_cap0.7": dict(start_factor=3.0, start_cap=0.7)}


def rescore_seed(args) -> dict:
    path, out = args
    seed = int(Path(path).stem.split("_")[1])
    z = np.load(path); tr_pr = pd.read_pickle(str(path).replace(".npz", "_pr.pkl"))
    conf = dict(s=z["s"], m=z["s"] * (1 - z["c"]))
    res = dict(seed=seed, arms={k: cv_metric(tr_pr, z["a"], conf[c], seed, **kw) for k, (c, kw) in POLICIES.items()})
    for m in MODEL_ARMS:  # each saved model arm under the shipped start rule and the model-arm policies
        if f"{m}_a" in z:
            for k, kw in MODEL_POLICIES.items():
                res["arms"][f"{m}_{k}"] = cv_metric(tr_pr, z[f"{m}_a"], z[f"{m}_s"], seed, **kw)
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, f"seed_{seed:03d}.json").write_text(json.dumps(res, indent=1))
    return res


def summarise(results) -> dict:
    """Paired comparison of each arm with base (exploration: p-values are descriptive, no adoption rule here)."""
    from scipy.stats import ttest_rel
    out = dict(seeds=len(results), arms={})
    arms = [k for k in results[0]["arms"] if all(k in r["arms"] for r in results)]
    for arm in arms:
        row = {}
        for al in ALPHAS:
            x = np.array([r["arms"][arm][al]["automation"] for r in results])
            y = np.array([r["arms"]["base"][al]["automation"] for r in results])
            f = np.array([r["arms"][arm][al]["fcr"] for r in results])
            d = x - y
            row[al] = dict(automation=float(x.mean()), fcr=float(f.mean()), diff=float(d.mean()),
                           diff_sd=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                           d_z=float(d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std(ddof=1) > 0 else 0.0,
                           p_one_sided=(float(ttest_rel(x, y, alternative="greater").pvalue)
                                        if arm != "base" and len(d) > 1 and d.std() > 0 else None),
                           wins=int((d > 0).sum()), losses=int((d < 0).sum()))
        out["arms"][arm] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cv_explore")
    ap.add_argument("--seed-from", type=int, default=0)
    ap.add_argument("--seed-to", type=int, default=N_SEEDS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--base-only", action="store_true", help="fit only the shipped HGB: base and policy arms")
    ap.add_argument("--rescore", action="store_true", help="re-score POLICIES from <out>/scores into <out>/rescore")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.rescore:
        from multiprocessing import Pool
        files = sorted((out / "scores").glob("seed_*.npz"))
        with Pool(max(1, a.workers)) as pool:
            results = list(pool.imap_unordered(rescore_seed, [(str(f), str(out / "rescore")) for f in files]))
        results.sort(key=lambda r: r["seed"])
        S = summarise(results); (out / "rescore_summary.json").write_text(json.dumps(S, indent=1))
        for arm, row in S["arms"].items():
            print(f"{arm:22s} " + "  ".join(f"@{al}: {v['automation'] * 100:6.2f}% (fcr {v['fcr'] * 100:.3f}%, diff "
                                            f"{v['diff'] * 100:+6.2f}, d {v['d_z']:+.2f}, wins {v['wins']}/{v['losses']})"
                                            for al, v in row.items()))
        return
    if not a.merge:
        n_tr = 6 if a.smoke else N_TR
        seeds = list(range(a.seed_from, a.seed_to))
        done = {int(p.stem.split("_")[1]) for p in (out / "seeds").glob("seed_*.json")} if not a.smoke else set()
        jobs = [(s, n_tr, str(out), a.base_only) for s in seeds if s not in done]  # resumable: finished seeds are kept
        if a.workers > 1:
            from multiprocessing import Pool
            with Pool(a.workers) as pool:
                list(pool.imap_unordered(run_seed, jobs))
        else:
            for j in jobs:
                run_seed(j)
    results = [json.loads(p.read_text()) for p in sorted((out / "seeds").glob("seed_*.json"))]
    S = summarise(results)
    (out / "cv_explore_summary.json").write_text(json.dumps(S, indent=1))
    for arm, row in S["arms"].items():
        print(f"{arm:7s} " + "  ".join(f"@{al}: {v['automation'] * 100:.2f}% (fcr {v['fcr'] * 100:.3f}%, diff "
                                       f"{v['diff'] * 100:+.2f}, d {v['d_z']:+.2f}, p {v['p_one_sided']})"
                                       for al, v in row.items()))


if __name__ == "__main__":
    main()
