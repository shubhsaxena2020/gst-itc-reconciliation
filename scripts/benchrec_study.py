"""Side study: the calibrate-and-certify layer on REAL anonymised data (BenchRec cash reconciliation, CC BY 4.0).

BenchRec (Kaggle: benchmarkteam/benchrec-real-world-cash-reconciliation-dataset) matches bank-statement lines (B) to
internal ledger lines (A) of a tier-1 bank, anonymised. It has no GST fields, so this is NOT a test of the GST model:
the same pipeline (candidate search -> gradient-boosted pair scorer -> one-to-one assignment -> Platt calibration on
out-of-fold training scores -> Learn-then-Test certification) is trained on BenchRec's own fields. The question is
whether certification keeps the false-match rate within target on real data.

Design: one-to-one matches only; one case = one value date (bank lines vs ledger lines of that date); time split by
value date: training < 2022-10-01, calibration 2022-10-01..2022-12-31, test 2023. The threshold grid comes from the
test period's scores without labels (as in the paper's in-domain external check).

Usage: python scripts/benchrec_study.py --data <dir with BenchRec_cash_v1.0_train.csv> --out results/benchrec [--days N]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.matchers import PairScorer  # noqa: E402

FEATS = ["amt_eq", "amt_absdiff_log", "amt_reldiff", "drcr_opp", "ref_sim", "ref_partial", "alloc_sim", "attr_sim",
         "digit_jacc", "n_cand_b", "n_cand_a", "same_amt", "sim_rank", "sim_gap"]
ALPHAS = [0.01, 0.005, 0.001, 0.0005]  # 0.05% is close to the exact-amount rule's own error rate
DIGITS = re.compile(r"\d{4,}")


@dataclass
class Case:
    case_id: str


def load_pairs(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = pd.read_csv(path / "BenchRec_cash_v1.0_train.csv", dtype=str)
    sz = tr.groupby("matchId").size(); one = set(sz[sz == 2].index)
    t = tr[tr.matchId.isin(one)]
    A = t[t.A_id.notna()][["matchId", "A_id", "A_allocation", "A_debitOrCredit", "A_amount", "A_valueDate",
                           "A_transactionReferences", "A_transactionAttributes"]].copy()
    B = t[t.B_id.notna()][["matchId", "B_id", "B_debitOrCredit", "B_amount", "B_valueDate", "B_transactionReferences",
                           "B_transactionAttributes"]].copy()
    A.columns = ["matchId", "id", "alloc", "drcr", "amount", "date", "ref", "attr"]
    B.columns = ["matchId", "id", "drcr", "amount", "date", "ref", "attr"]
    for d in (A, B):
        d["amount"] = d["amount"].astype(float); d["abs"] = d["amount"].abs()
        d[["ref", "attr"]] = d[["ref", "attr"]].fillna("")
    A["alloc"] = A["alloc"].fillna("")
    return A.reset_index(drop=True), B.reset_index(drop=True)


def digits(s: str) -> set:
    return set(DIGITS.findall(s))


def build_case(day: str, Bd: pd.DataFrame, Ad: pd.DataFrame):
    Bd = Bd.reset_index(drop=True); Ad = Ad.reset_index(drop=True)
    a_idx = {m: k for k, m in enumerate(Ad.matchId)}
    pr = pd.DataFrame(dict(true_2b=[a_idx.get(m, -1) for m in Bd.matchId], itc=Bd["abs"].to_numpy(),
                           kind=["match" if m in a_idx else "missing" for m in Bd.matchId]))
    order = np.argsort(Ad["abs"].to_numpy()); a_sorted = Ad["abs"].to_numpy()[order]
    rows = []
    a_dig = [digits(r + " " + al + " " + at) for r, al, at in zip(Ad.ref, Ad.alloc, Ad.attr)]
    for i, b in Bd.iterrows():
        lo, hi = np.searchsorted(a_sorted, b["abs"] * 0.95, "left"), np.searchsorted(a_sorted, b["abs"] * 1.05, "right")
        bd = digits(b.ref + " " + b.attr)
        for j in order[lo:hi]:
            a = Ad.iloc[j]
            if a.drcr == b.drcr:
                continue
            u = bd | a_dig[j]
            rows.append(dict(i=i, j=int(j), amt_eq=float(round(a["abs"], 2) == round(b["abs"], 2)),
                             amt_absdiff_log=float(np.log1p(abs(a["abs"] - b["abs"]))),
                             amt_reldiff=float(abs(a["abs"] - b["abs"]) / max(b["abs"], 1.0)), drcr_opp=1.0,
                             ref_sim=fuzz.token_set_ratio(b.ref, a.ref) / 100, ref_partial=fuzz.partial_ratio(b.ref, a.ref) / 100,
                             alloc_sim=fuzz.token_set_ratio(b.ref + " " + b.attr, a.alloc) / 100,
                             attr_sim=fuzz.token_set_ratio(b.attr, a.attr) / 100,
                             digit_jacc=(len(bd & a_dig[j]) / len(u)) if u else 0.0,
                             y=int(pr.true_2b.iloc[i] == j)))
    f = pd.DataFrame(rows, columns=["i", "j"] + FEATS[:9] + ["y"])
    if len(f):
        f["n_cand_b"] = f.groupby("i")["j"].transform("size"); f["n_cand_a"] = f.groupby("j")["i"].transform("size")
        f["same_amt"] = f.groupby("i")["amt_eq"].transform("sum")
        score = f["ref_sim"] + f["alloc_sim"] + f["digit_jacc"]
        f["sim_rank"] = score.groupby(f["i"]).rank(ascending=False, method="first")
        top = score.groupby(f["i"]).transform("max"); second = score.groupby(f["i"]).transform(lambda s: s.nlargest(2).iloc[-1])
        f["sim_gap"] = np.where(f["sim_rank"] == 1, top - second, score - top)
    else:
        for c in FEATS[9:]:
            f[c] = []
    # explicit dtypes: an empty day must not turn the concatenated label column into objects
    f = f.astype({**{c: float for c in FEATS}, "i": int, "j": int, "y": int})
    return (Case(f"d{day}"), pr, Ad, f)


def build_cases(A, B, start, end, max_days=None):
    days = sorted(d for d in B.date.unique() if start <= d < end)
    if max_days:
        days = days[-max_days:]  # most recent days (early years are sparse)
    out = []
    for d in days:
        out.append(build_case(d, B[B.date == d], A[A.date == d]))
    return out


def rule_baseline(items):
    """Clear a bank line only when exactly one ledger line of that date has the same amount (and opposite sign)."""
    A_, C_ = [], []
    for c, pr, b2b, f in items:
        a = np.full(len(pr), -1); clear = np.zeros(len(pr), bool)
        if len(f):
            ex_ = f[f.amt_eq == 1]
            cnt_i = ex_.groupby("i").size(); cnt_j = ex_.groupby("j").size()
            for _, r in ex_.iterrows():
                if cnt_i[r.i] == 1 and cnt_j[r.j] == 1:
                    a[int(r.i)] = int(r.j); clear[int(r.i)] = True
        A_.append(a); C_.append(clear)
    return np.concatenate(A_), np.concatenate(C_)


def residual_items(items, rule_a):
    """Remove candidate pairs that touch a bank line cleared by the rule or a ledger line it used."""
    out, k = [], 0
    for c, pr, b2b, f in items:
        a = rule_a[k:k + len(pr)]; k += len(pr)
        used_i = set(np.where(a >= 0)[0].tolist()); used_j = set(a[a >= 0].tolist())
        g = f[~f.i.isin(used_i) & ~f.j.isin(used_j)].reset_index(drop=True) if len(f) else f
        out.append((c, pr, b2b, g))
    return out


def certify_combined(n_rule, k_rule, conf, false, grid, alpha, delta=0.1):
    """Fixed-sequence LTT for the combined policy 'rule clears + model clears conf >= lam', strict -> lenient.
    The first hypothesis is the rule alone. Returns (rule_certified, lam): lam = +inf means the model adds nothing."""
    from gstrecon.risk import binom_pvalue
    if n_rule == 0 or binom_pvalue(k_rule, n_rule, alpha) > delta:
        return False, np.inf
    order = np.argsort(-conf); cs, fs = conf[order], np.cumsum(false[order])
    lam_ok = np.inf
    for lam in grid:
        m = int(np.searchsorted(-cs, -lam, side="right"))
        if binom_pvalue(k_rule + (int(fs[m - 1]) if m else 0), n_rule + m, alpha) <= delta:
            lam_ok = lam
        else:
            break
    return True, lam_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="results/benchrec")
    ap.add_argument("--days", type=int, default=None, help="limit days per period (smoke test)")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    A, B = load_pairs(Path(a.data))
    tr = build_cases(A, B, "2000-01-01", "2022-10-01", a.days)
    ca = build_cases(A, B, "2022-10-01", "2023-01-01", a.days)
    te = build_cases(A, B, "2023-01-01", "2099-01-01", a.days)
    print(f"cases: train {len(tr)}, calibration {len(ca)}, test {len(te)} | pairs: "
          f"{sum(len(x[3]) for x in tr)}, {sum(len(x[3]) for x in ca)}, {sum(len(x[3]) for x in te)} | {time.time() - t0:.0f}s",
          flush=True)
    tr_pr, ca_pr, te_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(te)
    cand_recall = float(np.mean([pr.true_2b.iloc[i] >= 0 and (f[(f.i == i) & (f.y == 1)].shape[0] > 0)
                                 for _, pr, _, f in te for i in range(len(pr))]))
    out = dict(cases=dict(train=len(tr), calibration=len(ca), test=len(te)), entries=dict(train=len(tr_pr), calibration=len(ca_pr),
               test=len(te_pr)), test_candidate_recall=cand_recall, seeds={})
    ra, rc = rule_baseline(te)
    m = metrics(te_pr, ra, rc); out["rule_unique_exact_amount"] = dict(automation=m["automation"], fcr=m["fcr"], recall=m["recall"])
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    for seed in range(a.seeds):
        tr_a, tr_raw = ex._oof_assign(tr, seed, features=FEATS)
        sc = PairScorer(seed=seed, features=FEATS).fit(ftr)
        ca_a, ca_raw = ex._assign(ca, sc); te_a, te_raw = ex._assign(te, sc)
        layer = ex.RiskLayer(tr_pr, tr_a, tr_raw).grid_from(te_pr, te_a, te_raw)
        res = {"argmax_0.5": {k: v for k, v in metrics(te_pr, te_a, (te_a >= 0) & (te_raw >= 0.5)).items()
                              if k in ("automation", "fcr", "recall")}}
        for alpha in ALPHAS:
            lam = layer.certify(ca_pr, ca_a, ca_raw, alpha)
            mm = metrics(te_pr, te_a, layer.decide(te_pr, te_a, te_raw))
            res[str(alpha)] = dict(certified=bool(np.isfinite(lam)), automation=mm["automation"], fcr=mm["fcr"],
                                   recall=mm["recall"], cleared=mm["cleared"], false_clear=mm["false_clear"])
        # risk-coverage on test (descriptive): clear the top-k by calibrated confidence, k = 1..n
        conf = layer.conf(te_pr, te_a, te_raw); fin = np.isfinite(conf); order = np.argsort(-np.where(fin, conf, -np.inf))
        true = te_pr["true_2b"].to_numpy()
        false = ((te_a != true) | (true < 0)).astype(int)[order] * fin[order]
        n = np.arange(1, len(order) + 1); cum = np.cumsum(false); cov = n / len(te_pr); fcr = cum / n
        idx = np.unique(np.linspace(0, int(fin.sum()) - 1, 300).astype(int))
        res["curve"] = dict(coverage=cov[idx].tolist(), fcr=fcr[idx].tolist())
        base_fcr = out["rule_unique_exact_amount"]["fcr"]
        ok = np.where(fcr[: int(fin.sum())] <= base_fcr)[0]
        res["automation_at_rule_fcr"] = float(cov[ok.max()]) if len(ok) else 0.0  # descriptive: threshold read off test
        # hybrid: rule first, then the model on the residual; the certificate covers the COMBINED policy
        from gstrecon.risk import coverage_grid
        ra_ca, rc_ca = rule_baseline(ca); ra_te, rc_te = rule_baseline(te)
        ca_true = ca_pr["true_2b"].to_numpy(); te_true = te_pr["true_2b"].to_numpy()
        n_r = int(rc_ca.sum()); k_r = int((rc_ca & ((ra_ca != ca_true) | (ca_true < 0))).sum())
        ca_ra, ca_rr = ex._assign(residual_items(ca, ra_ca), sc); te_ra, te_rr = ex._assign(residual_items(te, ra_te), sc)
        c_ca = layer.conf(ca_pr, ca_ra, ca_rr); c_te = layer.conf(te_pr, te_ra, te_rr)
        fin_ca = np.isfinite(c_ca) & ~rc_ca; fin_te = np.isfinite(c_te) & ~rc_te
        false_ca = ((ca_ra != ca_true) | (ca_true < 0)).astype(int)
        grid = coverage_grid(c_te[fin_te], start=0.0)  # unlabelled test-period residual scores
        hyb = {}
        for alpha in ALPHAS:
            rule_ok, lam = certify_combined(n_r, k_r, c_ca[fin_ca], false_ca[fin_ca], grid, alpha)
            model_clear = fin_te & (c_te >= lam) if (rule_ok and np.isfinite(lam)) else np.zeros(len(te_pr), bool)
            clear = (rc_te | model_clear) if rule_ok else np.zeros(len(te_pr), bool)
            a_comb = np.where(rc_te, ra_te, np.where(model_clear, te_ra, -1))
            mm = metrics(te_pr, a_comb, clear)
            hyb[str(alpha)] = dict(certified=rule_ok, automation=mm["automation"], fcr=mm["fcr"],
                                   model_added=int(model_clear.sum()))
        # descriptive: hybrid automation at the rule's own test FCR (model clearances added in confidence order)
        rule_m = metrics(te_pr, ra_te, rc_te); base_n, base_k = int(rc_te.sum()), int(rule_m["false_clear"])
        o_ = np.argsort(-np.where(fin_te, c_te, -np.inf))[: int(fin_te.sum())]
        add_false = np.cumsum(((te_ra != te_true) | (te_true < 0)).astype(int)[o_])
        tot_n = base_n + np.arange(1, len(o_) + 1); tot_f = base_k + add_false
        okm = np.where(tot_f / tot_n <= rule_m["fcr"] + 1e-12)[0]
        hyb["added_at_rule_fcr"] = int(okm.max() + 1) if len(okm) else 0
        hyb["automation_at_rule_fcr"] = float((base_n + hyb["added_at_rule_fcr"]) / len(te_pr))
        res["hybrid"] = hyb
        out["seeds"][seed] = res
        print(f"seed {seed}: " + ", ".join(f"a={k}: auto {v['automation']:.3f} fcr {v['fcr']:.4f}" for k, v in res.items()
                                            if k in [str(x) for x in ALPHAS]) + f", at rule FCR: {res['automation_at_rule_fcr']:.3f}"
              + " | hybrid: " + ", ".join(f"a={k}: auto {v['automation']:.3f} fcr {v['fcr']:.4f}" for k, v in res["hybrid"].items()
                                         if k in [str(x) for x in ALPHAS])
              + f", hybrid at rule FCR: {res['hybrid']['automation_at_rule_fcr']:.3f}", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "benchrec_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print("BENCHREC DONE", json.dumps({k: v for k, v in out.items() if k != "seeds"}, default=float), flush=True)


if __name__ == "__main__":
    main()
