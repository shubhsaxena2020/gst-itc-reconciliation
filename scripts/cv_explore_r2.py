"""CV-only exploration, round 2: feature ideas (29 Nov 2026). Spends NO test look. Pre-registered in CV-LOG.md ("Round 5").

Same procedure as scripts/cv_explore.py (training months only, high noise, out-of-fold scores over 5 month-folds, judged
by e2e.cv_certified's split procedure), on a FRESH seed range: base 11_000_000 + 1000*seed, k < 50 (seeds 0-39
exploration, 40-79 replication; seed 999 timing). Every arm is the shipped HGB (models/thresholds.json parameters) on
FEATURES plus one group of new features, scored under the shipped start rule (1.5x) and the capped rule (start3_cap0.7,
look-14 candidate C1), at 25 calibration months (the standard metric) and 20 (the tool's size).

Feature groups (exploration only; gstrecon/features.py and the shipped tool are unchanged):
  sup  supplier context within the month, by PAN: entries in the register and in GSTR-2B, the 2B excess, the share of
       the supplier's rows with no exact invoice-number counterpart on the other side, the share of repeated amounts.
       (Cross-month history - past mismatch rate, months active, filing regularity - cannot be tested: the generator's
       months are independent and draws discrepancies per document, so no supplier has a history. See CV-LOG.)
  inv  invoice-number shape / prefix / suffix / letter part, token-set and partial similarity, adjacent running number
  amt  signed difference, round-off pattern, round-hundred amount, tax-vs-rate consistency on each side, implied rates
  tim  signed date lag (register minus 2B), day of month, days to month end, same month
       (The generator's 2B has no filing date and draws 'timing' discrepancies independently of the date, so real filing
       lag cannot be tested either; these are the date-shape features the data does carry.)
  all  every group; all_ext every group + EXTRA_FEATURES

Usage: python scripts/cv_explore_r2.py --out results/cv_r2 [--seed-from 0 --seed-to 40] [--workers 4] [--smoke]
       python scripts/cv_explore_r2.py --out results/cv_r2 --merge
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.features import EXTRA_FEATURES, FEATURES  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import one_to_one  # noqa: E402
from gstrecon.models import make_clf  # noqa: E402
from cv_explore import ALPHAS, FOLDS, N_TR, NOISE, SHIPPED, cv_metric  # noqa: E402

BASE, N_SEEDS = 11_000_000, 80
SUP = ["sup_n_pr", "sup_n_2b", "sup_excess", "sup_pr_unexact", "sup_2b_unexact", "sup_amt_repeat"]
INV = ["inv_shape_eq", "inv_alpha_eq", "inv_prefix", "inv_suffix", "inv_len_diff", "inv_tset", "inv_partial",
       "inv_adjacent"]
AMT = ["taxable_signed", "taxable_roundoff", "b_round100", "pr_rate_err", "b_rate_err", "implied_rate_diff",
       "b_implied_vs_stated", "pr_split_odd"]
TIM = ["date_signed", "pr_dom", "b_dom", "pr_to_month_end", "date_month_eq"]
NEW = SUP + INV + AMT + TIM
ARMS = {"base": FEATURES, "sup": FEATURES + SUP, "inv": FEATURES + INV, "amt": FEATURES + AMT, "tim": FEATURES + TIM,
        "all": FEATURES + NEW, "all_ext": FEATURES + EXTRA_FEATURES + NEW}
POLICIES = {"s15": {}, "cap": dict(start_factor=3.0, start_cap=0.7),
            "s15_c20": dict(cal_months=20), "cap_c20": dict(start_factor=3.0, start_cap=0.7, cal_months=20)}
_D, _L = re.compile(r"\d"), re.compile(r"[A-Z]")


def _common(a: str, b: str, rev: bool = False) -> float:
    if rev:
        a, b = a[::-1], b[::-1]
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(len(a), len(b), 1)


def r2_features(pr: pd.DataFrame, b2b: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """New columns for the candidate pairs f (i, j) of one month; pr and b2b are the prepared frames."""
    from rapidfuzz.fuzz import partial_ratio, token_set_ratio
    i, j = f["i"].to_numpy(), f["j"].to_numpy()
    P, B = pr.iloc[i].reset_index(drop=True), b2b.iloc[j].reset_index(drop=True)
    o = pd.DataFrame(index=f.index)
    # --- supplier context (label-free; by PAN so a GSTIN typo still finds the supplier)
    n_pr, n_2b = pr.pan.value_counts(), b2b.pan.value_counts()
    o["sup_n_pr"] = np.log1p(P.pan.map(n_pr).fillna(0).to_numpy())
    o["sup_n_2b"] = np.log1p(B.pan.map(n_2b).fillna(0).to_numpy())
    o["sup_excess"] = (B.pan.map(n_2b).fillna(0) - B.pan.map(n_pr).fillna(0)).to_numpy()
    kp, kb = pr.pan + "|" + pr.inv_norm, b2b.pan + "|" + b2b.inv_norm
    pr_un = pd.Series(~kp.isin(set(kb)), index=pr.index).groupby(pr.pan).mean()
    b_un = pd.Series(~kb.isin(set(kp)), index=b2b.index).groupby(b2b.pan).mean()
    o["sup_pr_unexact"] = P.pan.map(pr_un).to_numpy()
    o["sup_2b_unexact"] = B.pan.map(b_un).to_numpy()
    amt = b2b.pan + "|" + b2b.taxable.round(0).astype(str)
    rep = (amt.map(amt.value_counts()) > 1).groupby(b2b.pan).mean()
    o["sup_amt_repeat"] = B.pan.map(rep).to_numpy()
    # --- invoice number
    pn, bn = P.inv_norm.tolist(), B.inv_norm.tolist()
    shape = lambda s: _L.sub("A", _D.sub("9", s))  # noqa: E731
    alpha = lambda s: _L.findall(s)  # noqa: E731
    o["inv_shape_eq"] = [int(bool(a) and shape(a) == shape(b)) for a, b in zip(pn, bn)]
    o["inv_alpha_eq"] = [int(alpha(a) == alpha(b)) for a, b in zip(pn, bn)]
    o["inv_prefix"] = [_common(a, b) for a, b in zip(pn, bn)]
    o["inv_suffix"] = [_common(a, b, rev=True) for a, b in zip(pn, bn)]
    o["inv_len_diff"] = [abs(len(a) - len(b)) for a, b in zip(pn, bn)]
    pr_raw, b_raw = P.inv_raw.str.upper().tolist(), B.inv_raw.str.upper().tolist()
    o["inv_tset"] = [token_set_ratio(a, b) / 100.0 if a and b else 0.0 for a, b in zip(pr_raw, b_raw)]
    o["inv_partial"] = [partial_ratio(a, b) / 100.0 if a and b else 0.0 for a, b in zip(pn, bn)]
    an = pd.to_numeric(P.inv_digits, errors="coerce").to_numpy(); bnum = pd.to_numeric(B.inv_digits, errors="coerce").to_numpy()
    gap = np.abs(an - bnum)
    o["inv_adjacent"] = ((gap >= 1) & (gap <= 3)).astype(int)
    # --- amounts and tax-rate consistency
    dt = P.taxable.to_numpy() - B.taxable.to_numpy(); adt = np.abs(dt)
    o["taxable_signed"] = np.sign(dt) * np.log1p(adt)
    o["taxable_roundoff"] = ((adt > 0) & (adt <= 1.0) & (np.abs(adt * 2 - np.round(adt * 2)) < 1e-6)).astype(int)
    o["b_round100"] = (np.abs(np.round(B.taxable.to_numpy(), 2)) % 100 == 0).astype(int)

    def rate_err(D):
        return np.abs(np.abs(D.itc.to_numpy()) - np.abs(D.taxable.to_numpy()) * D.rate.to_numpy().astype(float) / 100) \
            / np.maximum(np.abs(D.itc.to_numpy()), 1.0)
    o["pr_rate_err"], o["b_rate_err"] = rate_err(P), rate_err(B)
    imp = lambda D: 100 * np.abs(D.itc.to_numpy()) / np.maximum(np.abs(D.taxable.to_numpy()), 1.0)  # noqa: E731
    o["implied_rate_diff"] = np.abs(imp(P) - imp(B))
    o["b_implied_vs_stated"] = np.abs(imp(B) - B.rate.to_numpy().astype(float))
    o["pr_split_odd"] = (np.abs(np.abs(P.cgst.to_numpy()) - np.abs(P.sgst.to_numpy())) > 1.0).astype(int)
    # --- dates (timing shape)
    pdt, bdt = pd.to_datetime(P.inv_date), pd.to_datetime(B.inv_date)
    o["date_signed"] = (pdt - bdt).dt.days.clip(-90, 90).to_numpy(dtype=float)
    o["pr_dom"], o["b_dom"] = pdt.dt.day.to_numpy(dtype=float), bdt.dt.day.to_numpy(dtype=float)
    o["pr_to_month_end"] = (pdt.dt.days_in_month - pdt.dt.day).to_numpy(dtype=float)
    o["date_month_eq"] = ((pdt.dt.month == bdt.dt.month) & (pdt.dt.year == bdt.dt.year)).astype(int).to_numpy()
    assert list(o.columns) == NEW
    return o


def featurize(cases):
    items = ex._featurize(cases)
    out = []
    for c, pr, b2b, f in items:
        if len(f):
            f = pd.concat([f.reset_index(drop=True), r2_features(pr, b2b, f.reset_index(drop=True))], axis=1)
        else:
            f = f.reindex(columns=list(f.columns) + NEW)
        out.append((c, pr, b2b, f))
    return out


def oof(tr, seed, arms):
    """Out-of-fold assignment per arm over the same month folds as gstrecon.experiment._oof_assign / cv_explore.oof."""
    ids = np.arange(len(tr)); rng = np.random.default_rng(seed); rng.shuffle(ids)
    parts = np.array_split(ids, FOLDS)
    A = {m: [None] * len(tr) for m in arms}; S = {m: [None] * len(tr) for m in arms}
    for k in range(FOLDS):
        hold = set(parts[k].tolist())
        fit = pd.concat([tr[i][3] for i in ids if i not in hold], ignore_index=True)
        clf = {m: make_clf("hgb", SHIPPED, seed).fit(fit[ARMS[m]].to_numpy(float), fit["y"].to_numpy()) for m in arms}
        for i in parts[k]:
            c, pr, b2b, f = tr[i]
            for m in arms:
                p = clf[m].predict_proba(f[ARMS[m]].to_numpy(float))[:, 1] if len(f) else np.zeros(0)
                A[m][i], S[m][i] = one_to_one(f, p, len(pr), len(b2b))
    return {m: (np.concatenate(A[m]), np.concatenate(S[m])) for m in arms}


def run_seed(args) -> dict:
    seed, n_tr, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    t0 = time.time()
    tr = featurize(make_cases("tr", n_tr, BASE + 1000 * seed, NOISE))
    tr_pr = ex._concat_pr(tr)
    t1 = time.time()
    S = oof(tr, seed, list(ARMS))
    res = dict(seed=seed, n_tr=n_tr, rows=len(tr_pr), arms={}, seconds=dict(features=round(t1 - t0, 1)))
    import e2e  # the explorer's base metric must equal the pre-registered selection metric
    a, s = S["base"]
    ref = e2e.cv_certified(tr_pr, a, s, seed)
    for m, (a, s) in S.items():
        for pk, kw in POLICIES.items():
            res["arms"][f"{m}_{pk}"] = cv_metric(tr_pr, a, s, seed, **kw)
    for al in ALPHAS:
        assert abs(ref[al]["automation"] - res["arms"]["base_s15"][al]["automation"]) < 1e-12, al
    sc = Path(out, "scores"); sc.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sc / f"seed_{seed:03d}.npz", **{f"{m}_{x}": v for m, (aa, ss) in S.items()
                                                       for x, v in (("a", aa), ("s", ss))})
    tr_pr[["case", "true_2b", "kind", "itc", "pan"]].to_pickle(sc / f"seed_{seed:03d}_pr.pkl")
    res["seconds"]["total"] = round(time.time() - t0, 1)
    g = lambda k: res["arms"][k]["0.001"]["automation"]  # noqa: E731
    print(f"seed {seed}: cv auto@0.1% (cap) " + " ".join(f"{m} {g(m + '_cap'):.3f}" for m in ARMS)
          + f" ({res['seconds']['total']}s)", flush=True)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:03d}.json").write_text(json.dumps(res, indent=1))
    return res


def summarise(results) -> dict:
    """Each arm against base under the SAME policy (paired over seeds); exploration, p-values descriptive."""
    from scipy.stats import ttest_rel
    out = dict(seeds=len(results), seed_list=[r["seed"] for r in results], arms={})
    for key in results[0]["arms"]:
        m, pk = key.split("_", 1) if not key.startswith("all_ext") else ("all_ext", key[len("all_ext_"):])
        ref = f"base_{pk}"
        row = {}
        for al in ALPHAS:
            x = np.array([r["arms"][key][al]["automation"] for r in results])
            y = np.array([r["arms"][ref][al]["automation"] for r in results])
            d = x - y; sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
            row[al] = dict(automation=float(x.mean()), fcr=float(np.mean([r["arms"][key][al]["fcr"] for r in results])),
                           over=float(np.mean([r["arms"][key][al]["over"] for r in results])),
                           diff=float(d.mean()), d_z=float(d.mean() / sd) if sd > 0 else 0.0,
                           p_one_sided=float(ttest_rel(x, y, alternative="greater").pvalue) if sd > 0 else None,
                           wins=int((d > 0).sum()), losses=int((d < 0).sum()))
        out["arms"][key] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cv_r2")
    ap.add_argument("--seed-from", type=int, default=0)
    ap.add_argument("--seed-to", type=int, default=40)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.merge:
        n_tr = 6 if a.smoke else N_TR
        done = {int(p.stem.split("_")[1]) for p in (out / "seeds").glob("seed_*.json")} if not a.smoke else set()
        jobs = [(s, n_tr, str(out)) for s in range(a.seed_from, a.seed_to) if s not in done]
        if a.workers > 1:
            from multiprocessing import Pool
            with Pool(a.workers) as pool:
                list(pool.imap_unordered(run_seed, jobs))
        else:
            for j in jobs:
                run_seed(j)
    results = [json.loads(p.read_text()) for p in sorted((out / "seeds").glob("seed_*.json"))]
    S = summarise(results)
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    for key, row in S["arms"].items():
        print(f"{key:14s} " + "  ".join(f"@{al}: {v['automation'] * 100:6.2f}% (fcr {v['fcr'] * 100:.3f}%, over "
                                        f"{v['over'] * 100:4.1f}%, diff {v['diff'] * 100:+5.2f}, d {v['d_z']:+.2f}, "
                                        f"{v['wins']}/{v['losses']})" for al, v in row.items()))


if __name__ == "__main__":
    main()
