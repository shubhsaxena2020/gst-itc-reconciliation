"""End-to-end model selection, training, calibration, certification and export (runs on Kaggle CPU).

Protocol (high noise, every seed independent):
  months:  25 training, 20 calibration, 20 test, 10 unlabelled grid months, all generated afresh per seed
  tuning:  each candidate family is tuned with Optuna (TPE, fixed number of trials) on grouped K-fold CV log-loss
           over the TRAINING months only; the current HGB configuration is scored under the same CV
  model:   the tuned configuration of each family runs through the full pipeline: out-of-fold scores on the training
           months -> calibration (Platt vs isotonic chosen by grouped CV on those out-of-fold scores) -> threshold grid
           from the unlabelled months -> certification on the calibration months at each alpha -> ONE evaluation on
           the test months
  choice:  the winning family is chosen on mean CV log-loss only; it replaces the current HGB only if a paired test
           across seeds shows it is better by more than the noise (one-sided paired t-test, p < 0.05)
  export:  the chosen configuration is retrained on the reconcile tool's own months and exported with its thresholds,
           a model card, version pins and a small verification set for the local reproduction check

Usage: python scripts/e2e.py --out /kaggle/working/e2e [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.features import FEATURES  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.matchers import PairScorer  # noqa: E402
from gstrecon.models import FAMILIES, HGB_CURRENT, Scorer, make_clf, scorer_factory, suggest  # noqa: E402
from gstrecon.risk import make_calibrator  # noqa: E402

ALPHAS = [0.01, 0.005, 0.001]
CFG = dict(seeds=list(range(10)), trials=12, folds=3, n_tr=25, n_ca=20, n_te=20, n_gr=10, noise="high", base=2_200_000,
           disc_scale=1.0)
SMOKE = dict(seeds=[0, 1], trials=2, folds=2, n_tr=4, n_ca=4, n_te=3, n_gr=2, noise="high", base=2_200_000, disc_scale=1.0)


def available_families() -> list[str]:
    ok = []
    for fam in FAMILIES:
        try:
            make_clf(fam, {}, 0); ok.append(fam)
        except (ImportError, OSError) as e:  # library missing (or its native part) on this image: logged and skipped;
            # any other error is a bug and must stop the study instead of silently dropping a family
            print(f"family {fam} unavailable: {e!r}", flush=True)
    return ok


def months(cfg, seed, offset=0):
    b = cfg["base"] + 1000 * seed + offset
    mk = lambda p, n, o: ex._featurize(make_cases(p, n, b + o, cfg["noise"], disc_scale=cfg.get("disc_scale", 1.0)))  # noqa: E731
    return mk("tr", cfg["n_tr"], 0), mk("ca", cfg["n_ca"], 300), mk("te", cfg["n_te"], 600), mk("gr", cfg["n_gr"], 900)


FRESH = 7919  # fold-seed offset for re-scoring: a month split that tuning never saw


def cv_logloss(tr, family, params, seed, folds, fold_seed: int | None = None) -> float:
    """Grouped K-fold CV log-loss over TRAINING months (a month is never split across folds)."""
    from sklearn.metrics import log_loss
    ids = np.arange(len(tr)); rng = np.random.default_rng(seed if fold_seed is None else fold_seed); rng.shuffle(ids)
    out = []
    for part in np.array_split(ids, folds):
        hold = set(part.tolist())
        fit = pd.concat([tr[i][3] for i in ids if i not in hold], ignore_index=True)
        val = pd.concat([tr[i][3] for i in part], ignore_index=True)
        clf = make_clf(family, params, seed).fit(fit[FEATURES].to_numpy(float), fit["y"].to_numpy())
        p = np.clip(clf.predict_proba(val[FEATURES].to_numpy(float))[:, 1], 1e-7, 1 - 1e-7)
        out.append(log_loss(val["y"].to_numpy(), p, labels=[0, 1]))
    return float(np.mean(out))


def tune(tr, family, seed, cfg) -> dict:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(lambda t: cv_logloss(tr, family, suggest(family, t), seed, cfg["folds"]), n_trials=cfg["trials"])
    best = suggest(family, optuna.trial.FixedTrial(study.best_params))
    return dict(params=best, cv_logloss=float(study.best_value),
                trials=[dict(params=t.params, value=t.value) for t in study.trials])


def choose_calibration(tr_pr, tr_a, tr_raw, seed, folds) -> tuple[str, dict]:
    """Platt vs isotonic by grouped CV (folds = training months) on the out-of-fold assignment scores."""
    from sklearn.metrics import log_loss
    ok = tr_a >= 0
    y = ex._correct(tr_pr, tr_a)[ok].astype(int); raw = tr_raw[ok]; case = tr_pr["case"].to_numpy()[ok]
    cases = np.unique(case); rng = np.random.default_rng(seed); rng.shuffle(cases)
    scores = {}
    for kind in ("platt", "isotonic"):
        ll = []
        for part in np.array_split(cases, folds):
            te = np.isin(case, part)
            if te.all() or not te.any():
                continue
            cb = make_calibrator(kind).fit(raw[~te], y[~te])
            ll.append(log_loss(y[te], np.clip(cb(raw[te]), 1e-6, 1 - 1e-6), labels=[0, 1]))
        scores[kind] = float(np.mean(ll)) if ll else float("inf")
    return min(scores, key=scores.get), scores


def pipeline(tr, ca, te, gr, seed, family, params, folds, calib_diag=None, cv_cases=None) -> dict:
    """calib_diag: optional calibrator kinds ("platt", "isotonic", "beta", "raw") re-certified on the same scores as a
    diagnostic (res["calib_diag"]); the main result is unchanged. cv_cases: compute the CV selection metric only on these
    training months' out-of-fold scores (so arms with more training months are judged on the same months)."""
    ex.PairScorer = scorer_factory(family, params)
    try:
        ftr = pd.concat([f for *_, f in tr], ignore_index=True)
        tr_pr, cal_pr, te_pr, gr_pr = ex._concat_pr(tr), ex._concat_pr(ca), ex._concat_pr(te), ex._concat_pr(gr)
        tr_a, tr_raw = ex._oof_assign(tr, seed)
        sc = Scorer(seed, None, family, params).fit(ftr)
        ca_a, ca_raw = ex._assign(ca, sc); te_a, te_raw = ex._assign(te, sc); gr_a, gr_raw = ex._assign(gr, sc)
        calib, cal_scores = choose_calibration(tr_pr, tr_a, tr_raw, seed, folds)
        if cv_cases is None:
            cv_auto = cv_certified(tr_pr, tr_a, tr_raw, seed)
        else:
            m = tr_pr["case"].isin(set(cv_cases)).to_numpy()
            cv_auto = cv_certified(tr_pr[m].reset_index(drop=True), tr_a[m], tr_raw[m], seed)
        layer = ex.RiskLayer(tr_pr, tr_a, tr_raw, calib=calib).grid_from(gr_pr, gr_a, gr_raw)
        res = dict(calibration=calib, calibration_cv_logloss=cal_scores, cv_auto=cv_auto, alphas={})
        for alpha in ALPHAS:
            lam = layer.certify(cal_pr, ca_a, ca_raw, alpha)
            m = metrics(te_pr, te_a, layer.decide(te_pr, te_a, te_raw))
            res["alphas"][str(alpha)] = dict(threshold=float(lam), certified=bool(np.isfinite(lam)), automation=m["automation"],
                                             fcr=m["fcr"], recall=m["recall"], value_fcr=m["value_fcr"], cleared=m["cleared"],
                                             false_clear=m["false_clear"])
        if calib_diag:
            res["calib_diag"] = {}
            for kind in calib_diag:
                L = (ex.RiskLayer(tr_pr, tr_a, tr_raw, calibrate=False) if kind == "raw"
                     else ex.RiskLayer(tr_pr, tr_a, tr_raw, calib=kind)).grid_from(gr_pr, gr_a, gr_raw)
                res["calib_diag"][kind] = {}
                for alpha in ALPHAS:
                    lam = L.certify(cal_pr, ca_a, ca_raw, alpha)
                    m = metrics(te_pr, te_a, L.decide(te_pr, te_a, te_raw))
                    res["calib_diag"][kind][str(alpha)] = dict(certified=bool(np.isfinite(lam)), automation=m["automation"],
                                                               fcr=m["fcr"], false_clear=m["false_clear"])
        return res, (sc, layer)
    finally:
        ex.PairScorer = PairScorer


def run_seed(args) -> dict:
    seed, cfg, fams, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    t0 = time.time()
    tr, ca, te, gr = months(cfg, seed)
    res = dict(seed=seed, cfg={k: v for k, v in cfg.items() if k != "seeds"}, families={})
    cur = dict(params=HGB_CURRENT, cv_logloss=cv_logloss(tr, "hgb", HGB_CURRENT, seed, cfg["folds"]), trials=[],
               cv_fresh=cv_logloss(tr, "hgb", HGB_CURRENT, seed, cfg["folds"], fold_seed=seed + FRESH))
    cur["test"], _ = pipeline(tr, ca, te, gr, seed, "hgb", HGB_CURRENT, cfg["folds"])
    cur["cv_auto"] = cur["test"]["cv_auto"]
    res["current_hgb"] = cur
    for fam in fams:
        t1 = time.time()
        tuned = tune(tr, fam, seed, cfg)
        # unbiased re-score: the tuned configuration on a fresh month split (tuning's best value is a minimum over trials)
        tuned["cv_fresh"] = cv_logloss(tr, fam, tuned["params"], seed, cfg["folds"], fold_seed=seed + FRESH)
        tuned["test"], _ = pipeline(tr, ca, te, gr, seed, fam, tuned["params"], cfg["folds"])
        tuned["cv_auto"] = tuned["test"]["cv_auto"]
        tuned["seconds"] = round(time.time() - t1, 1)
        res["families"][fam] = tuned
        print(f"seed {seed} {fam}: cv {tuned['cv_logloss']:.5f} auto@0.1% {tuned['test']['alphas']['0.001']['automation']:.3f} "
              f"({tuned['seconds']}s)", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    Path(out, "seeds").mkdir(parents=True, exist_ok=True)
    Path(out, "seeds", f"seed_{seed:02d}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


SELECT_ALPHAS = [0.001, 0.01]


def cv_certified(tr_pr, tr_a, tr_raw, seed, repeats: int = 5) -> dict:
    """Selection metric (fixed 28 Nov 2026, commit edc1227 01:39 IST, before the main run's test numbers existed): certified automation
    estimated on TRAINING months only. With out-of-fold scores, the months are split into halves A/B (repeats x both
    directions): a threshold is certified on one half (grid from the other half's scores, labels unused) and its
    automation and false-clearance rate are measured on the other half. Raw scores suffice: a strictly monotone
    calibrator does not change which entries the plain policy clears."""
    cases = np.unique(tr_pr["case"].to_numpy()); case = tr_pr["case"].to_numpy()
    acc = {str(a): dict(automation=[], fcr=[]) for a in SELECT_ALPHAS}
    for r in range(repeats):
        perm = np.random.default_rng(seed * 100 + r).permutation(cases)
        halves = [set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])]
        for cal, ev in [(halves[0], halves[1]), (halves[1], halves[0])]:
            mc = np.isin(case, list(cal)); me = np.isin(case, list(ev))
            cal_pr = tr_pr[mc].reset_index(drop=True); ev_pr = tr_pr[me].reset_index(drop=True)
            layer = ex.RiskLayer(tr_pr, tr_a, tr_raw, calibrate=False).grid_from(ev_pr, tr_a[me], tr_raw[me])
            for a in SELECT_ALPHAS:
                layer.certify(cal_pr, tr_a[mc], tr_raw[mc], a)
                m = metrics(ev_pr, tr_a[me], layer.decide(ev_pr, tr_a[me], tr_raw[me]))
                acc[str(a)]["automation"].append(m["automation"]); acc[str(a)]["fcr"].append(m["fcr"])
    return {a: dict(automation=float(np.mean(v["automation"])), fcr=float(np.mean(v["fcr"]))) for a, v in acc.items()}


def decide_automation(results: list[dict], fams: list[str], alpha: float = 0.05, target: str = "0.001") -> dict:
    """Primary rule: among families whose CV false-clearance rate stays within target at both alphas, pick the highest
    mean CV certified automation at alpha = 0.1%; promote over the current HGB only if a one-sided paired t-test across
    seeds (Bonferroni over the families) says it clears more. CV log-loss (`decide`) is reported as a diagnostic."""
    from scipy import stats
    get = lambda r, f: (r["current_hgb"] if f == "current" else r["families"][f])["cv_auto"]  # noqa: E731
    table = {}
    for f in fams + ["current"]:
        au = np.array([get(r, f)[target]["automation"] for r in results])
        table[f] = dict(auto_mean=float(au.mean()), auto_sd=float(au.std(ddof=1)) if len(au) > 1 else 0.0,
                        fcr={a: float(np.mean([get(r, f)[a]["fcr"] for r in results])) for a in map(str, SELECT_ALPHAS)})
    ok = [f for f in fams if all(table[f]["fcr"][a] <= float(a) for a in table[f]["fcr"])]
    winner = max(ok, key=lambda f: table[f]["auto_mean"]) if ok else None
    cur = np.array([get(r, "current")[target]["automation"] for r in results])
    if winner is None:
        return dict(rule="cv_certified_automation", table=table, eligible=ok, winner=None, p_value=1.0,
                    level=alpha / max(len(fams), 1), mean_improvement=0.0, promote=False, chosen="hgb_current")
    w = np.array([get(r, winner)[target]["automation"] for r in results]); d = w - cur
    t = stats.ttest_rel(w, cur, alternative="greater") if len(results) > 1 else None
    p = float(t.pvalue) if t is not None and np.isfinite(t.pvalue) else (0.0 if d.mean() > 0 and np.all(d == d[0]) else 1.0)
    level = alpha / max(len(fams), 1)
    promote = bool(p < level and d.mean() > 0)
    return dict(rule="cv_certified_automation", table=table, eligible=ok, winner=winner, p_value=p, level=level,
                mean_improvement=float(d.mean()), improvement_sd=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                promote=promote, chosen=(winner if promote else "hgb_current"))


def decide(results: list[dict], fams: list[str], alpha: float = 0.05) -> dict:
    """Winner = lowest mean CV log-loss; promoted over the current HGB only if a one-sided paired t-test across seeds,
    Bonferroni-corrected for the number of candidate families, says so. Uses the fresh-split re-score when present,
    because tuning's own CV value is the minimum over trials and therefore optimistic."""
    from scipy import stats
    key = "cv_fresh" if all("cv_fresh" in r["current_hgb"] for r in results) else "cv_logloss"
    cur = np.array([r["current_hgb"][key] for r in results])
    table = {f: dict(cv_mean=float(np.mean([r["families"][f][key] for r in results])),
                     cv_sd=float(np.std([r["families"][f][key] for r in results], ddof=1)) if len(results) > 1 else 0.0)
             for f in fams}
    winner = min(table, key=lambda f: table[f]["cv_mean"])
    w = np.array([r["families"][winner][key] for r in results])
    d = cur - w  # positive = winner better
    t = stats.ttest_rel(cur, w, alternative="greater") if len(results) > 1 else None
    p = float(t.pvalue) if t is not None else 1.0
    level = alpha / max(len(fams), 1)
    promote = bool(p < level and d.mean() > 0)
    return dict(table=table, score=key, current_cv_mean=float(cur.mean()),
                current_cv_sd=float(cur.std(ddof=1)) if len(cur) > 1 else 0.0, winner=winner,
                mean_improvement=float(d.mean()), improvement_sd=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                p_value=p, level=level, promote=promote, chosen=(winner if promote else "hgb_current"))


def export(decision, results, cfg, fams, out: Path, n_tr_tool: int = 30):
    """Retrain the chosen configuration on the reconcile tool's months and export it (n_tr_tool training months)."""
    import joblib
    full = cfg.get("full", False)
    ecfg = dict(cfg, base=950_000, disc_scale=1.0, n_tr=n_tr_tool if full else cfg["n_tr"], n_ca=20 if full else cfg["n_ca"],
                n_te=3, n_gr=10 if full else cfg["n_gr"])
    tr, ca, te, gr = months(ecfg, 0)  # seed 0 of the tool's base: same months as `reconcile train`
    if decision["promote"]:
        fam = decision["winner"]; tuned = tune(tr, fam, 0, cfg); params = tuned["params"]
    else:
        fam, params, tuned = "hgb", HGB_CURRENT, None
    res, (sc, layer) = pipeline(tr, ca, te, gr, 0, fam, params, cfg["folds"])
    thresholds = {a: v["threshold"] for a, v in res["alphas"].items()}
    cal_pr, ca_a, ca_raw = ex._concat_pr(ca), *ex._assign(ca, sc)
    layer.certify(cal_pr, ca_a, ca_raw, 0.001)  # the tool's default target
    versions = {k: metadata.version(k) for k in ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "rapidfuzz"]}
    lib = {"lgbm": "lightgbm", "xgb": "xgboost", "cat": "catboost"}.get(fam)
    if lib:
        versions[lib] = metadata.version(lib)
    mdir = out / "models"; mdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(scorer=sc, layer=layer, alpha=0.001, delta=ex.DELTA, certified_on="synthetic generator (e2e kernel)",
                     noise=cfg["noise"], family=fam, params=params, calibration=res["calibration"], thresholds=thresholds,
                     versions=versions), mdir / "recon_model.joblib")
    (mdir / "thresholds.json").write_text(json.dumps(dict(family=fam, params=params, calibration=res["calibration"],
                                                          delta=ex.DELTA, thresholds=thresholds), indent=1, default=float))
    (mdir / "requirements-model.txt").write_text(f"# python {platform.python_version()} (Kaggle image)\n"
                                                + "".join(f"{k}=={v}\n" for k, v in versions.items()))
    # verification set: the export run's 3 test months; the local check must reproduce these numbers
    te_pr = ex._concat_pr(te); te_a, te_raw = ex._assign(te, sc)
    clr = layer.decide(te_pr, te_a, te_raw); m = metrics(te_pr, te_a, clr)
    verify = dict(cases=dict(base=950_000 + 600, n=ecfg["n_te"], noise=cfg["noise"]),
                  raw_sum=float(np.round(te_raw, 6).sum()), cleared=int(clr.sum()), automation=m["automation"],
                  fcr=m["fcr"], decisions_sha256=hashlib.sha256(clr.astype(np.uint8).tobytes()).hexdigest())
    (mdir / "verify.json").write_text(json.dumps(verify, indent=1))
    return dict(family=fam, params=params, tuning=tuned, export_eval=res, thresholds=thresholds, versions=versions, verify=verify)


def model_card(decision, summary, exp, out: Path):
    dl = decision.get("logloss_diagnostic", decision)
    T = decision.get("table", {})
    def cvauto(f):
        return f"{T[f]['auto_mean'] * 100:.1f}" if f in T and "auto_mean" in T[f] else "n/a"
    rows = chr(10).join(f"| {f} | {cvauto(f)} | {v['cv_mean']:.5f} ± {v['cv_sd']:.5f} | "
                     f"{summary[f]['0.001']['automation'] * 100:.1f} ± {summary[f]['0.001']['automation_sd'] * 100:.1f} | "
                     f"{summary[f]['0.001']['fcr'] * 100:.3f} | {summary[f]['0.001']['certified']} |" for f, v in dl["table"].items())
    cur = summary["hgb_current"]["0.001"]
    rule = (f"the family with the highest cross-validated certified automation at α = 0.1% on training months, among those "
            f"whose CV false-clearance rate stays within target, replaces the current HGB only if a one-sided paired t-test "
            f"across seeds gives p < {decision.get('level', 0.05):.4f} (Bonferroni). CV log-loss is a diagnostic only."
            if decision.get("rule") == "cv_certified_automation" else
            f"lowest CV log-loss, paired t-test p < {decision.get('level', 0.05):.4f}.")
    card = f"""# Model card: GST ITC reconciliation pair scorer (exported by the e2e kernel)

**Chosen model:** `{exp['family']}` with parameters `{json.dumps(exp['params'])}`; calibration: {exp['export_eval']['calibration']}.
**Decision rule:** {rule}
Best candidate: {decision.get('winner')}; mean gain {decision.get('mean_improvement', 0.0):.4f}, p = {decision.get('p_value', 1.0):.4f}
→ {'promoted' if decision.get('promote') else 'not promoted: the current HGB is kept'}.

## Data
Synthetic buyer-months from the project's generator (high noise; valid GSTINs; GST 2.0 rates; seven discrepancy kinds).
Per seed: 25 training, 20 calibration, 20 test and 10 unlabelled grid months, generated independently. Exported model:
30 training months, 20 calibration months, 10 grid months from the reconcile tool's base seed.

## Features
29 pair features (GSTIN/PAN agreement and checksum repair, invoice-number agreement and similarity, amount/tax/rate
differences, document type and date, neighbourhood competition); see `gstrecon/features.py`.

## Candidate comparison ({next(iter(summary.values()))['0.001']['seeds']} seeds; test months used once)
| Family | CV certified automation at α = 0.1% (%) | CV log-loss (mean ± sd) | Test automation at α = 0.1% (%) | Test FCR at α = 0.1% (%) | Runs certified |
|---|---|---|---|---|---|
{rows}
| current HGB | {cvauto('current')} | {dl['current_cv_mean']:.5f} ± {dl['current_cv_sd']:.5f} | {cur['automation'] * 100:.1f} ± {cur['automation_sd'] * 100:.1f} | {cur['fcr'] * 100:.3f} | {cur['certified']} |

## Certified thresholds of the exported model (δ = {ex.DELTA})
{json.dumps(exp['thresholds'], indent=1)}

## Limitations
Trained and certified on synthetic data only; the guarantee holds for data resembling the calibration months, so
re-certify on a firm's own reviewed reconciliations (`python -m gstrecon.reconcile certify`, about 2.3/α reviewed
clearances). Entries of one month are not independent, so the bound is approximate. Not covered: imports, reverse
charge, amendments, multi-period carry-forward.

## Environment
{json.dumps(exp['versions'], indent=1)}
"""
    (out / "models" / "model_card.md").write_text(card, encoding="utf-8")


def summarise(results, fams) -> dict:
    out = {}
    for name in fams + ["hgb_current"]:
        get = (lambda r: r["current_hgb"]["test"]) if name == "hgb_current" else (lambda r, n=name: r["families"][n]["test"])
        out[name] = {}
        for a in [str(x) for x in ALPHAS]:
            v = [get(r)["alphas"][a] for r in results]; au = [x["automation"] for x in v]
            out[name][a] = dict(automation=float(np.mean(au)), automation_sd=float(np.std(au, ddof=1)) if len(au) > 1 else 0.0,
                                fcr=float(np.mean([x["fcr"] for x in v])), certified=int(sum(x["certified"] for x in v)),
                                violations=int(sum(x["fcr"] > float(a) for x in v)), seeds=len(v))
        out[name]["calibration"] = dict(pd.Series([get(r)["calibration"] for r in results]).value_counts())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e2e")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--disc-scale", type=float, default=None, help="multiply genuine-discrepancy rates (robustness run)")
    ap.add_argument("--seeds", type=int, default=None); ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--base", type=int, default=None, help="seed base (keep runs disjoint)")
    ap.add_argument("--no-export", action="store_true", help="compare models only; do not train or write a model")
    a = ap.parse_args()
    cfg = dict(SMOKE if a.smoke else CFG, full=not a.smoke)
    if a.disc_scale is not None:
        cfg["disc_scale"] = a.disc_scale
    if a.seeds is not None:
        cfg["seeds"] = list(range(a.seeds))
    if a.trials is not None:
        cfg["trials"] = a.trials
    if a.base is not None:
        cfg["base"] = a.base
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fams = available_families()
    print("families:", fams, "| cfg:", cfg, flush=True)
    from multiprocessing import Pool
    jobs = [(s, cfg, fams, str(out)) for s in cfg["seeds"]]
    with Pool(min(a.workers, len(jobs))) as pool:
        results = sorted(pool.map(run_seed, jobs, chunksize=1), key=lambda r: r["seed"])
    decision = decide_automation(results, fams)
    decision["logloss_diagnostic"] = decide(results, fams)
    summary = summarise(results, fams)
    print("decision:", json.dumps(decision), flush=True)
    if a.no_export:
        (out / "e2e_summary.json").write_text(json.dumps(dict(cfg=cfg, families=fams, decision=decision, summary=summary),
                                                          indent=1, default=float))
        print("E2E DONE (no export)", json.dumps(dict(winner=decision["winner"], promote=decision["promote"])), flush=True)
        return
    exp = export(decision, results, cfg, fams, out)
    model_card(decision, summary, exp, out)
    (out / "e2e_summary.json").write_text(json.dumps(dict(cfg={k: v for k, v in cfg.items()}, families=fams,
                                                          decision=decision, summary=summary,
                                                          export={k: v for k, v in exp.items() if k != "tuning"},
                                                          export_tuning=exp["tuning"]), indent=1, default=float))
    print("E2E DONE", json.dumps(dict(chosen=exp["family"], verify=exp["verify"])), flush=True)


if __name__ == "__main__":
    main()
