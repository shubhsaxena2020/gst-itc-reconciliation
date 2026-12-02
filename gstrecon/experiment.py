"""One experimental run: train / calibrate / test on independently generated cases.

Usage: python -m gstrecon.experiment --noise medium --seed 3 --out results/runs
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import metrics
from .features import FEATURES, build
from .generate import make_cases
from .matchers import FellegiSunter, PairScorer, exact_key, fuzzy, one_to_one, rule_based
from .risk import coverage_grid, ltt_threshold, make_calibrator

ALPHAS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
DELTA = 0.1
NORM_FEATS = {"inv_norm_eq", "inv_digits_eq", "gstin_fixed_eq", "inv_num_logdiff", "date_swap_eq"}
CONTEXT_FEATS = {"n_cand_pr", "n_cand_b2b", "sim_rank", "sim_gap", "amt_rank", "n_same_amount"}


def _ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def _featurize(cases):
    out = []
    for c in cases:
        pr, b2b, f = build(c)
        out.append((c, pr, b2b, f))
    return out


def _concat_pr(items):
    return pd.concat([pr.assign(case=c.case_id) for c, pr, _, _ in items], ignore_index=True)


def _assign(items, scorer=None, fs=None, kind="ml"):
    """Per case: score candidate pairs and solve the one-to-one assignment."""
    A, S = [], []
    for c, pr, b2b, f in items:
        if len(f) == 0:
            A.append(np.full(len(pr), -1)); S.append(np.zeros(len(pr))); continue
        if kind == "ml":
            sc = scorer.predict(f)
        elif kind == "fs":
            sc = fs.posterior(f)
        elif kind == "ml_indep":  # ablation: independent best candidate per row, no 1:1 constraint
            sc = scorer.predict(f)
            a = np.full(len(pr), -1); s = np.zeros(len(pr))
            g = f.assign(s=sc).sort_values("s", ascending=False).drop_duplicates("i")
            a[g.i.to_numpy()] = g.j.to_numpy(); s[g.i.to_numpy()] = g.s.to_numpy()
            A.append(a); S.append(s); continue
        a, s = one_to_one(f, sc, len(pr), len(b2b))
        A.append(a); S.append(s)
    return np.concatenate(A), np.concatenate(S)


def _det(items, fn):
    A, S = [], []
    for c, pr, b2b, f in items:
        if len(f) == 0:
            A.append(np.full(len(pr), -1)); S.append(np.zeros(len(pr))); continue
        a, s = fn(f, len(pr), len(b2b))
        A.append(a); S.append(s)
    return np.concatenate(A), np.concatenate(S)


def _correct(pr, a):
    t = pr["true_2b"].to_numpy()
    return (a == t) & (t >= 0)


class RiskLayer:
    """Calibration + risk control, fitted only on training (out-of-fold) data, then
    certified on the calibration set with Learn-then-Test.

    plain:       confidence = calibrated P(correct)            -> bounds the false-clearance rate
    value-aware: confidence = -(1 - P(correct)) * ITC (rupees)  -> same bound, but spends the
                 error budget on low-value invoices first, cutting rupees at risk
    calibrate=False uses the raw model score in the value-aware loss (ablation).

    The threshold grid must be fixed independently of the calibration set AND be on the scale of the
    deployed scorer: out-of-fold scores come from fold models whose score range differs from the full
    model's, so a grid built from them can start above every calibration score and make the fixed-
    sequence test stop at a near-empty threshold. `grid_from` therefore builds the grid from an
    independent UNLABELLED batch scored by the deployed model (labels are never used).
    """

    def __init__(self, tr_pr, tr_a, tr_raw, value_aware=False, calibrate=True, calib="platt"):
        ok = tr_a >= 0
        self.value_aware, self.calibrate, self.calib = value_aware, calibrate, calib
        self.cb = make_calibrator(calib).fit(tr_raw[ok], _correct(tr_pr, tr_a)[ok]) if calibrate else None
        self.grid_conf = self.conf(tr_pr, tr_a, tr_raw)
        self.grid = coverage_grid(self.grid_conf)

    def grid_from(self, pr, a, raw):
        """Threshold grid = confidence levels clearing 30%..100% of an independent unlabelled batch."""
        self.grid_conf = self.conf(pr, a, raw)
        self.grid = coverage_grid(self.grid_conf)
        return self

    def prob(self, raw):
        if len(raw) == 0:
            return np.zeros(0)
        return self.cb(raw) if self.calibrate else raw

    def conf(self, pr, a, raw):
        p = self.prob(raw)
        c = -(1 - p) * pr["itc"].abs().to_numpy() if self.value_aware else p
        return np.where(a >= 0, c, -np.inf)

    def certify(self, cal_pr, cal_a, cal_raw, alpha, start_factor=1.5, start_cap=None):
        c = self.conf(cal_pr, cal_a, cal_raw)
        keep = np.isfinite(c)
        false = (~_correct(cal_pr, cal_a)).astype(int)
        # With zero errors, certifying alpha needs at least ln(delta)/ln(1-alpha) clearances, so a stricter grid point can
        # never pass and, tested first, would end the fixed sequence. Start where 1.5x that many of the calibration
        # proposals would be cleared (at least 30% coverage). Uses only the calibration sample size, never labels.
        # start_factor / start_cap: the look-14 candidate C1 (3.0 / 0.7: start at 3x, but never beyond 70% coverage
        # unless the 1.5x rule asks for more), the same rule as scripts/cv_explore.cv_metric. Defaults = shipped rule.
        need = np.log(DELTA) / np.log(1 - alpha)
        n = max(int(keep.sum()), 1)
        s0 = start_factor * need / n
        if start_cap is not None:
            s0 = min(s0, max(start_cap, 1.5 * need / n))
        start = float(min(max(0.30, s0), 1.0))
        self.grid = coverage_grid(self.grid_conf, start=start)
        self.lam = ltt_threshold(c[keep], false[keep], alpha, DELTA, self.grid)
        return self.lam

    def decide(self, pr, a, raw):
        c = self.conf(pr, a, raw)
        return np.isfinite(c) & (c >= self.lam)


def _oof_assign(tr, seed, features=None, folds=5):
    """Out-of-fold assignment scores for the training cases (for calibration and the grid)."""
    ids = np.arange(len(tr)); rng = np.random.default_rng(seed); rng.shuffle(ids)
    parts = np.array_split(ids, folds)
    A = [None] * len(tr); S = [None] * len(tr)
    for k in range(folds):
        hold = set(parts[k].tolist())
        fit_f = pd.concat([tr[i][3] for i in ids if i not in hold], ignore_index=True)
        sc = PairScorer(seed=seed, features=features).fit(fit_f)
        for i in parts[k]:
            a, s = _assign([tr[i]], sc)
            A[i], S[i] = a, s
    return np.concatenate(A), np.concatenate(S)


def run(noise: str, seed: int, n_train=25, n_cal=20, n_test=20, n_grid=10, light=False) -> dict:
    t0 = time.time()
    base = 100_000 * (1 + ["low", "medium", "high"].index(noise)) + 1000 * seed
    tr = _featurize(make_cases("tr", n_train, base, noise))
    ca = _featurize(make_cases("ca", n_cal, base + 300, noise))
    te = _featurize(make_cases("te", n_test, base + 600, noise))
    gr = _featurize(make_cases("gr", n_grid, base + 900, noise))  # unlabelled: only its scores set the grid
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    cal_pr, te_pr, gr_pr = _concat_pr(ca), _concat_pr(te), _concat_pr(gr)
    res = dict(noise=noise, seed=seed, n_train_pairs=len(ftr), methods={})

    def record(name, a, clear, extra=None):
        m = metrics(te_pr, a, clear)
        if extra:
            m.update(extra)
        res["methods"][name] = m
        return m

    # deterministic baselines
    for name, fn in [("exact_key", exact_key), ("rule_based", rule_based), ("fuzzy", fuzzy)]:
        a, s = _det(te, fn)
        record(name, a, a >= 0)
        res.setdefault("_rows", {})[name] = a

    # Fellegi-Sunter (unsupervised, EM on training pairs)
    fs = FellegiSunter().fit(ftr)
    a, s = _assign(te, fs=fs, kind="fs")
    record("fellegi_sunter", a, (a >= 0) & (s >= 0.5), dict(fs_m=fs.m.round(3).tolist(), fs_u=fs.u.round(3).tolist()))

    # learned scorer: out-of-fold scores on training cases feed calibration + grid
    tr_pr = _concat_pr(tr)
    tr_a, tr_raw = _oof_assign(tr, seed)
    scorer = PairScorer(seed=seed).fit(ftr)
    ca_a, ca_raw = _assign(ca, scorer)
    te_a, te_raw = _assign(te, scorer)
    gr_a, gr_raw = _assign(gr, scorer)
    record("ml_argmax", te_a, (te_a >= 0) & (te_raw >= 0.5))
    record("ml_fixed_0.99", te_a, (te_a >= 0) & (te_raw >= 0.99))
    plain = RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
    value = RiskLayer(tr_pr, tr_a, tr_raw, value_aware=True).grid_from(gr_pr, gr_a, gr_raw)
    # calibration quality of the Platt map, measured on the (untouched) test set
    ok = te_a >= 0
    p_te = plain.prob(te_raw[ok]); y_te = _correct(te_pr, te_a)[ok].astype(float)
    res["calibration"] = dict(brier_raw=float(np.mean((te_raw[ok] - y_te) ** 2)),
                              brier_platt=float(np.mean((p_te - y_te) ** 2)),
                              ece_raw=_ece(te_raw[ok], y_te), ece_platt=_ece(p_te, y_te))
    for alpha in ALPHAS:
        for tag, layer in [("ours", plain), ("ours_value", value)]:
            lam = layer.certify(cal_pr, ca_a, ca_raw, alpha)
            clr = layer.decide(te_pr, te_a, te_raw)
            record(f"{tag}_a{alpha}", te_a, clr, dict(threshold=float(lam), alpha=alpha))
            if tag == "ours" and alpha == 0.01:
                res["_rows"]["ours_a0.01"] = np.where(clr, te_a, -1)

    if not light:
        # ablations at alpha = 0.01
        nocal = RiskLayer(tr_pr, tr_a, tr_raw, value_aware=True, calibrate=False).grid_from(gr_pr, gr_a, gr_raw)
        nocal.certify(cal_pr, ca_a, ca_raw, 0.01)
        record("abl_value_no_calibration", te_a, nocal.decide(te_pr, te_a, te_raw))
        ca_a2, ca_r2 = _assign(ca, scorer, kind="ml_indep"); te_a2, te_r2 = _assign(te, scorer, kind="ml_indep")
        gr_a2, gr_r2 = _assign(gr, scorer, kind="ml_indep")
        lay = RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a2, gr_r2)
        lay.certify(cal_pr, ca_a2, ca_r2, 0.01)
        record("abl_no_assignment", te_a2, lay.decide(te_pr, te_a2, te_r2))
        for tag, drop in [("abl_no_norm_features", NORM_FEATS), ("abl_no_context_features", CONTEXT_FEATS)]:
            feats = [f for f in FEATURES if f not in drop]
            sc2 = PairScorer(seed=seed, features=feats).fit(ftr)
            tr_a3, tr_r3 = _oof_assign(tr, seed, features=feats)
            ca_a3, ca_r3 = _assign(ca, sc2); te_a3, te_r3 = _assign(te, sc2); gr_a3, gr_r3 = _assign(gr, sc2)
            lay = RiskLayer(tr_pr, tr_a3, tr_r3).grid_from(gr_pr, gr_a3, gr_r3)
            lay.certify(cal_pr, ca_a3, ca_r3, 0.01)
            record(tag, te_a3, lay.decide(te_pr, te_a3, te_r3))
        # risk-coverage curve of the learned scorer on test (for the figure)
        conf = plain.conf(te_pr, te_a, te_raw); order = np.argsort(-conf)
        fl = (~_correct(te_pr, te_a)).astype(int)[order]; fin = np.isfinite(conf[order])
        cum = np.cumsum(fl * fin); n = np.arange(1, len(fl) + 1)
        idx = np.unique(np.linspace(0, fin.sum() - 1, 200).astype(int))
        res["risk_coverage"] = dict(coverage=(n[idx] / len(te_pr)).tolist(), fcr=(cum[idx] / n[idx]).tolist())

    # stage contribution: which tier first resolves each genuine match
    true = te_pr["true_2b"].to_numpy(); gen = true >= 0
    tiers = np.full(len(te_pr), "unresolved", dtype=object)
    for name in ["fuzzy", "rule_based", "exact_key"]:  # later assignment wins -> earliest tier
        ok = res["_rows"][name] == true
        tiers[ok & gen] = name
    ours_ok = (res["_rows"]["ours_a0.01"] == true) & gen & (tiers == "unresolved")
    tiers[ours_ok] = "learned_only"
    res["stage_contribution"] = {t: int((tiers[gen] == t).sum()) for t in ["exact_key", "rule_based", "fuzzy", "learned_only", "unresolved"]}
    res["noise_tag_counts"] = te_pr.loc[gen, "noise"].str.split(",").explode().replace("", "clean").value_counts().to_dict()
    res["feature_importance_proxy"] = None
    res.pop("_rows")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def run_shift(seed: int, src="low", dst="high", n_train=25, n_cal=20, n_test=20, n_grid=10) -> dict:
    """Distribution shift: train and certify on `src`-noise cases, deploy on `dst`.
    The certificate assumes calibration and deployment data are exchangeable, so
    this measures what happens when a firm's data gets messier after certification,
    and whether re-certifying on a small recent sample restores the bound."""
    t0 = time.time()
    base = 900_000 + 1000 * seed
    tr = _featurize(make_cases("tr", n_train, base, src))
    ca = _featurize(make_cases("ca", n_cal, base + 300, src))
    ca_new = _featurize(make_cases("cn", n_cal, base + 450, dst))  # recent data, new regime
    te = _featurize(make_cases("te", n_test, base + 600, dst))
    go = _featurize(make_cases("go", n_grid, base + 750, src))  # unlabelled grid batches: old regime ...
    gn = _featurize(make_cases("gn", n_grid, base + 900, dst))  # ... and recent regime
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    tr_pr, cal_pr, cn_pr, te_pr = _concat_pr(tr), _concat_pr(ca), _concat_pr(ca_new), _concat_pr(te)
    go_pr, gn_pr = _concat_pr(go), _concat_pr(gn)
    tr_a, tr_raw = _oof_assign(tr, seed)
    scorer = PairScorer(seed=seed).fit(ftr)
    ca_a, ca_raw = _assign(ca, scorer); cn_a, cn_raw = _assign(ca_new, scorer); te_a, te_raw = _assign(te, scorer)
    go_a, go_raw = _assign(go, scorer); gn_a, gn_raw = _assign(gn, scorer)
    res = dict(seed=seed, src=src, dst=dst, methods={})
    for alpha in ALPHAS:
        lay = RiskLayer(tr_pr, tr_a, tr_raw).grid_from(go_pr, go_a, go_raw)
        lam = lay.certify(cal_pr, ca_a, ca_raw, alpha)
        res["methods"][f"stale_a{alpha}"] = dict(metrics(te_pr, te_a, lay.decide(te_pr, te_a, te_raw)), threshold=float(lam), alpha=alpha)
        lam = lay.grid_from(gn_pr, gn_a, gn_raw).certify(cn_pr, cn_a, cn_raw, alpha)
        res["methods"][f"recert_a{alpha}"] = dict(metrics(te_pr, te_a, lay.decide(te_pr, te_a, te_raw)), threshold=float(lam), alpha=alpha)
    for name, fn in [("rule_based", rule_based), ("fuzzy", fuzzy)]:
        a, _ = _det(te, fn)
        res["methods"][name] = metrics(te_pr, a, a >= 0)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", default="medium")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--shift", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.shift:
        res = run_shift(args.seed)
        (out / f"shift_s{args.seed:02d}.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps({k: (round(v["automation"], 3), round(v["fcr"], 4)) for k, v in res["methods"].items()}, indent=0))
        return
    res = run(args.noise, args.seed, light=args.light)
    (out / f"{args.noise}_s{args.seed:02d}.json").write_text(json.dumps(res, indent=1, default=float))
    best = {k: (round(v["automation"], 3), round(v["fcr"], 4)) for k, v in res["methods"].items()}
    print(json.dumps(dict(noise=args.noise, seed=args.seed, secs=res["seconds"], automation_fcr=best), indent=0))


if __name__ == "__main__":
    main()
