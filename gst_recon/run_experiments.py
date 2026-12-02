"""One command regenerates everything (study protocol, Part 12):

    python -m gst_recon.run_experiments                 # every stage, in the protocol's order
    python -m gst_recon.run_experiments --stage 10 --workers 4
    python -m gst_recon.run_experiments --smoke         # pipeline check on generator-check seeds; touches no split

Writes results/gst_recon/ (JSON + figures, never hand-edited) and provenance (config, splits, requirements, Python
version, git commit). Seeds come only from config.SEEDS (splits.json); the test seeds are read only by the Part 10
stages (10, ablation, sweeps, errors), after the thresholds are fixed on the calibration seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import baselines as BL, classify as CL, clean, config as C, evaluate as E, features, gen, model as M  # noqa: E402
from . import risk as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gst_recon"
EASY = dict(HARD=dict(credit_debit=False, grouped=False, reused_numbers=False))
SEEDS = dict(C.SEEDS)
SMOKE = dict(train=[7_777_001], tuning=[7_777_002], calibration=[7_777_003, 7_777_004], test=[7_777_005, 7_777_006],
             test_extra=[])
TRIALS = C.TUNE_TRIALS


# ---------------------------------------------------------------- data
def data(seed: int, cfg: dict | None = None) -> dict:
    """Generated, self-tested, cleaned and featurised data for one seed. Labels (y, T) are kept beside, never as input."""
    d = gen.generate(seed, cfg)
    gen.self_test(d, cfg)
    B, G = clean.prepare(d["books"], d["gstr2b"])
    f = features.build(B, G)
    T = E.true_links(d)
    y = np.array([(i, j) in T for i, j in zip(f["i"], f["j"])], dtype=int)
    return dict(d=d, B=B, G=G, f=f, y=y, T=T, seed=seed, cfg=cfg)


def X(D, cols=None):
    return D["f"][cols or features.FEATURES].to_numpy(float)


def tax_at_stake(D):
    return D["B"]["tax"].abs().to_numpy()[D["f"]["i"].to_numpy()]


def baseline_links(D) -> dict:
    B, G, f = D["B"], D["G"], D["f"]
    return {"M0": BL.m0_exact(B, G), "M1": BL.m1_rules(B, G), "M2": BL.m2_fuzzy(B, G), "M4": BL.m4_record_linkage(B, G, f)}


def provenance() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    import sklearn
    return dict(python=sys.version, platform=platform.platform(), git_commit=commit, sklearn=sklearn.__version__,
                pandas=pd.__version__, numpy=np.__version__, config={k: getattr(C, k) for k in dir(C) if k.isupper()},
                seeds_used=SEEDS, splits=json.loads((Path(__file__).parent / "splits.json").read_text()),
                requirements=(ROOT / "requirements.txt").read_text().splitlines(), time=time.strftime("%Y-%m-%d %H:%M:%S"))


def _pool(fn, jobs, workers):
    if workers > 1 and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            return p.map(fn, jobs)
    return [fn(j) for j in jobs]


# ---------------------------------------------------------------- Parts 5-6
def stage3() -> dict:
    t0 = time.time(); res = {}
    tr, tu = data(SEEDS["train"][0]), data(SEEDS["tuning"][0])
    so = ["serial_eq", "serial_gap_log"]  # Part 5 check: serial-only model, easy vs hard
    res["serial_only"] = {}
    for name, (a, b) in (("easy", (data(SEEDS["train"][0], EASY), data(SEEDS["tuning"][0], EASY))), ("hard", (tr, tu))):
        clf = M.make_hgb().fit(X(a, so), a["y"])
        L = M.link(b["B"], b["G"], b["f"], clf.predict_proba(X(b, so))[:, 1], 0.5, grouped=False)
        res["serial_only"][name] = E.link_metrics(L, b["T"])
    res["class_balance"] = dict(pairs=int(len(tr["y"])), positives=int(tr["y"].sum()), share=float(tr["y"].mean()))
    w = M.rupee_weights(tax_at_stake(tr))
    res["tuning"] = M.tune(X(tr), tr["y"], X(tu), tu["y"], trials=TRIALS)
    res["tuning_weighted"] = M.tune(X(tr), tr["y"], X(tu), tu["y"], weight=w, trials=TRIALS)
    models = {"M3_plain": M.make_hgb(res["tuning"]["params"]).fit(X(tr), tr["y"]),
              "M3_weighted": M.make_hgb(res["tuning_weighted"]["params"]).fit(X(tr), tr["y"], sample_weight=w)}
    res["link_tuning_seed"] = {k: E.link_metrics(v, tu["T"]) for k, v in baseline_links(tu).items()}
    for name, clf in models.items():
        p = clf.predict_proba(X(tu))[:, 1]
        res["link_tuning_seed"][name] = E.link_metrics(M.link(tu["B"], tu["G"], tu["f"], p, 0.5), tu["T"])
        res["link_tuning_seed"][name + "_no_groups"] = E.link_metrics(
            M.link(tu["B"], tu["G"], tu["f"], p, 0.5, grouped=False), tu["T"])
    best = max(res["link_tuning_seed"][k]["f1"] for k in ("M0", "M1", "M2", "M4"))
    res["check_f1_above_baselines"] = {k: v["f1"] > best for k, v in res["link_tuning_seed"].items() if k.startswith("M3")}
    # Part 10.5 ablation 5, second view: permutation importance on the TUNING seed (average precision)
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(models["M3_weighted"], X(tu), tu["y"], scoring="average_precision", n_repeats=3,
                                random_state=C.MODEL_SEED)
    res["permutation_importance_tuning"] = dict(zip(features.FEATURES, map(float, pi.importances_mean)))
    res["seconds"] = round(time.time() - t0, 1)
    return res


def trained_models(cols=None) -> dict:
    """Plain and rupee-weighted M3, refitted deterministically from the stage-3 tuned settings (train seed only)."""
    st = json.loads((OUT / "stage3_model.json").read_text())
    tr = data(SEEDS["train"][0])
    w = M.rupee_weights(tax_at_stake(tr))
    return {"M3_plain": M.make_hgb(st["tuning"]["params"]).fit(X(tr, cols), tr["y"]),
            "M3_weighted": M.make_hgb(st["tuning_weighted"]["params"]).fit(X(tr, cols), tr["y"], sample_weight=w)}


# ---------------------------------------------------------------- shared M3 pipeline
def decide(D, clf, cal, tau: float = 0.5, cols=None) -> dict:
    """Pair scores -> (calibrated) -> links (Hungarian + subset groups) -> statuses -> row confidence."""
    raw = clf.predict_proba(X(D, cols))[:, 1] if len(D["f"]) else np.zeros(0)
    p = cal(raw) if cal is not None else raw
    L = M.link(D["B"], D["G"], D["f"], p, tau)
    pm = dict(zip(zip(D["f"]["i"], D["f"]["j"]), p))
    L["p_cal"] = [pm.get((i, j), np.nan) for i, j in zip(L["i"], L["j"])]
    sb, sg = CL.classify(D["B"], D["G"], L)
    conf = R.row_confidence(len(D["B"]), D["f"]["i"].to_numpy(), p, L)
    return dict(raw=raw, p=p, links=L, sb=sb, sg=sg, conf=conf, **truth_view(D, L))


def truth_view(D, L) -> dict:
    tb, tg = CL.true_statuses(D["d"])
    linked, truth = {}, {}
    for i, j in zip(L["i"], L["j"]):
        linked.setdefault(int(i), set()).add(int(j))
    for i, j in D["T"]:
        truth.setdefault(i, set()).add(j)
    wrong = np.array([linked.get(i, set()) != truth.get(i, set()) for i in range(len(D["B"]))])
    return dict(tb=tb, tg=tg, is_exc=tb != "ok", wrong_link=wrong)


def fit_calibrators(cal_sets, clf, cols=None) -> dict:
    s = np.concatenate([clf.predict_proba(X(D, cols))[:, 1] for D in cal_sets]); y = np.concatenate([D["y"] for D in cal_sets])
    return {k: M.Calibrated(k).fit(s, y) for k in ("isotonic", "platt")}


def thresholds_on(cal_sets, clf, cal, cols=None):
    dec = [decide(D, clf, cal, cols=cols) for D in cal_sets]
    cat = lambda k: np.concatenate([x[k] for x in dec])  # noqa: E731
    conf, ok, exc, wrong = cat("conf"), cat("sb") == "ok", cat("is_exc"), cat("wrong_link")
    out = {}
    for al in C.ALPHAS:
        ch = R.choose_threshold(conf, ok, exc, al)
        ch["on_calibration"] = R.outcome(conf, ok, exc, wrong, ch["threshold"])
        out[str(al)] = ch
    return out, R.coverage_risk_curve(conf, ok, exc), len(conf)


# ---------------------------------------------------------------- Parts 7-8
def stage4(models: dict) -> dict:
    res = {}
    cal_sets = [data(s) for s in SEEDS["calibration"]]
    tu = data(SEEDS["tuning"][0])
    for name, clf in models.items():
        cals = fit_calibrators(cal_sets, clf)
        raw = clf.predict_proba(X(tu))[:, 1]
        chk = dict(ece_raw=E.ece(raw, tu["y"], C.ECE_BINS), brier_raw=E.brier(raw, tu["y"]),
                   reliability_raw=E.reliability(raw, tu["y"], C.ECE_BINS))
        for k, cb in cals.items():
            pc = cb(raw)
            chk.update({f"ece_{k}": E.ece(pc, tu["y"], C.ECE_BINS), f"brier_{k}": E.brier(pc, tu["y"]),
                        f"reliability_{k}": E.reliability(pc, tu["y"], C.ECE_BINS)})
        thr, curve, n = thresholds_on(cal_sets, clf, cals[C.CALIBRATOR])
        thr_raw, _, _ = thresholds_on(cal_sets, clf, None)
        res[name] = dict(calibration_check_on_tuning_seed=chk, thresholds=thr, thresholds_uncalibrated=thr_raw,
                         coverage_risk_curve_calibration=curve, calibration_rows=n)
    return res


# ---------------------------------------------------------------- Part 10
def row_metrics(D, links, sb, sg, auto, pairs_p=None) -> dict:
    """Every Part 10.2 metric for one method on one seed. auto: books rows whose decision is accepted unreviewed."""
    from sklearn.metrics import f1_score
    tv = truth_view(D, links)
    tb, is_exc, wrong = tv["tb"], tv["is_exc"], tv["wrong_link"]
    B, G = D["B"], D["G"]
    lk = E.link_metrics(links, D["T"])
    pred_exc = sb != "ok"
    auto_ok = auto & ~pred_exc
    fc = auto_ok & is_exc
    true_itc = CL.itc_at_risk(B, G, CL.true_links_frame(D["d"]), tb)
    out = dict(link_precision=lk["precision"], link_recall=lk["recall"], link_f1=lk["f1"],
               status_accuracy=float((sb == tb).mean()),
               status_macro_f1=float(f1_score(tb, sb, labels=CL.STATUSES, average="macro", zero_division=0)),
               exceptions_raised=int(pred_exc.sum() + (sg == "missing_in_books").sum()),
               spurious_exceptions=int((pred_exc & ~is_exc).sum()),
               share_auto_cleared=float(auto_ok.mean()), coverage=float(auto.mean()), review_share=float(1 - auto.mean()),
               false_clear=int(fc.sum()), itc_wrongly_cleared=float(B.loc[fc, "tax"].abs().sum()),
               risk=float(fc.sum() / auto_ok.sum()) if auto_ok.sum() else 0.0,
               risk_strict=float((auto_ok & (is_exc | wrong)).sum() / auto_ok.sum()) if auto_ok.sum() else 0.0,
               itc_at_risk_error=float(abs(CL.itc_at_risk(B, G, links, sb) - true_itc)), itc_at_risk_true=true_itc,
               n_books=len(B))
    if pairs_p is not None and len(D["y"]):
        out.update(ece=E.ece(pairs_p, D["y"], C.ECE_BINS), brier=E.brier(pairs_p, D["y"]))
    return out


def eval_seed(job) -> dict:
    """All methods on one test seed (and optional generator cfg for the sweeps)."""
    seed, cfg, models, cals, thr, which = job
    D = data(seed, cfg)
    res = {}
    if "baselines" in which:
        for name, L in baseline_links(D).items():
            sb, sg = CL.classify(D["B"], D["G"], L)
            res[name] = row_metrics(D, L, sb, sg, np.ones(len(D["B"]), bool))
    for name, clf in models.items():
        dec = decide(D, clf, cals[name])
        res[name] = row_metrics(D, dec["links"], dec["sb"], dec["sg"], np.ones(len(D["B"]), bool), dec["p"])
        for al in C.ALPHAS:
            t = thr[name]["thresholds"][str(al)]["threshold"]
            res[f"{name}+risk@{al}"] = row_metrics(D, dec["links"], dec["sb"], dec["sg"], dec["conf"] >= t, dec["p"])
        if "uncalibrated" in which:
            du = decide(D, clf, None)
            for al in C.ALPHAS:
                t = thr[name]["thresholds_uncalibrated"][str(al)]["threshold"]
                res[f"{name}+risk_uncal@{al}"] = row_metrics(D, du["links"], du["sb"], du["sg"], du["conf"] >= t, du["raw"])
        if "errors" in which and name == "M3_weighted":
            t = thr[name]["thresholds"]["0.01"]["threshold"]; tv = truth_view(D, dec["links"])
            auto = dec["conf"] >= t; ok = dec["sb"] == "ok"
            pick = lambda m: D["B"].loc[m, ["row_id", "gstin", "inv_no", "inv_date", "doc_type", "taxable", "tax"]].assign(  # noqa: E731
                pred_status=dec["sb"][m], conf=dec["conf"][m], true_status=tv["tb"][m],
                injected=D["d"]["truth_books"]["injected"].to_numpy()[m], grouped=D["d"]["truth_books"]["grouped"].to_numpy()[m],
                wrong_link=tv["wrong_link"][m], seed=seed).to_dict("records")
            res["_errors"] = dict(wrongly_cleared=pick(auto & ok & (tv["is_exc"] | tv["wrong_link"])),
                                  wrongly_flagged=pick(~(auto & ok) & ~tv["is_exc"]))
    return dict(seed=seed, cfg=cfg, methods=res)


def setup_eval(cols=None):
    models = trained_models(cols)
    st4 = json.loads((OUT / "stage4_calibration_risk.json").read_text())
    cal_sets = [data(s) for s in SEEDS["calibration"]]
    cals = {k: fit_calibrators(cal_sets, clf, cols)[C.CALIBRATOR] for k, clf in models.items()}
    return models, cals, st4


def key_test(runs) -> dict:
    out = {}
    for name in [k for k in runs[0]["methods"] if "+risk" in k]:
        al = float(name.split("@")[1]); r = np.array([x["methods"][name]["risk"] for x in runs])
        cov = np.array([x["methods"][name]["coverage"] for x in runs])
        out[name] = dict(alpha=al, mean_risk=float(r.mean()), max_risk=float(r.max()),
                         sd_risk=float(r.std(ddof=1)) if len(r) > 1 else 0.0,
                         share_seeds_within=float((r <= al).mean()), seeds_over=int((r > al).sum()),
                         mean_coverage=float(cov.mean()),
                         total_false_clear=int(sum(x["methods"][name]["false_clear"] for x in runs)))
    return out


def summarise(runs) -> dict:
    keys = [k for k in runs[0]["methods"] if not k.startswith("_")]
    out = {}
    for k in keys:
        m = {}
        for met in runs[0]["methods"][k]:
            v = np.array([x["methods"][k][met] for x in runs], float)
            m[met] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
        out[k] = m
    return out


def wilcoxons(runs) -> dict:
    g = lambda k, met: [x["methods"][k][met] for x in runs]  # noqa: E731
    pairs = {"rules vs ML (M3_weighted vs M2), link F1": ("M3_weighted", "M2", "link_f1"),
             "rules vs ML (M3_weighted vs M2), false clearances": ("M3_weighted", "M2", "false_clear"),
             "unweighted vs weighted, link F1": ("M3_weighted", "M3_plain", "link_f1"),
             "unweighted vs weighted, ITC wrongly cleared (risk @1%)": ("M3_weighted+risk@0.01", "M3_plain+risk@0.01", "itc_wrongly_cleared"),
             "with vs without abstention (@1%), false clearances": ("M3_weighted+risk@0.01", "M3_weighted", "false_clear"),
             "calibrated vs uncalibrated (@1%), coverage": ("M3_weighted+risk@0.01", "M3_weighted+risk_uncal@0.01", "coverage"),
             "calibrated vs uncalibrated (@1%), risk": ("M3_weighted+risk@0.01", "M3_weighted+risk_uncal@0.01", "risk"),
             "M4 vs M3_weighted, link F1": ("M3_weighted", "M4", "link_f1")}
    return {k: E.wilcoxon(g(a, m), g(b, m)) for k, (a, b, m) in pairs.items()
            if a in runs[0]["methods"] and b in runs[0]["methods"]}


def stage10(workers=1) -> dict:
    models, cals, st4 = setup_eval()
    which = ("baselines", "uncalibrated", "errors")
    runs = _pool(eval_seed, [(s, None, models, cals, st4, which) for s in SEEDS["test"]], workers)
    tiny = np.mean([r["methods"]["M3_weighted+risk@0.01"]["false_clear"] for r in runs]) < 5
    extra = []
    if tiny and SEEDS["test_extra"]:  # Part 10.4: 30 seeds when false-clearance counts per run are tiny
        extra = _pool(eval_seed, [(s, None, models, cals, st4, which) for s in SEEDS["test_extra"]], workers)
    allr = runs + extra
    errs = [r["methods"].pop("_errors") for r in allr if "_errors" in r["methods"]]
    return dict(seeds=[r["seed"] for r in allr], used_test_extra=bool(extra), per_seed=allr, summary=summarise(allr),
                key_test=key_test(allr), wilcoxon=wilcoxons(allr),
                errors=dict(wrongly_cleared=[e for x in errs for e in x["wrongly_cleared"]],
                            wrongly_flagged=[e for x in errs for e in x["wrongly_flagged"]]))


def stage10_extra(workers=1) -> dict:
    """Part 10.4: test seeds 11-30 with the pipeline FROZEN (models refitted from stage 3, thresholds from stage 4;
    nothing re-chosen). Pre-registered in NOTES.md before the run."""
    models, cals, st4 = setup_eval()
    which = ("baselines", "uncalibrated", "errors")
    runs = _pool(eval_seed, [(s, None, models, cals, st4, which) for s in SEEDS["test_extra"]], workers)
    errs = [r["methods"].pop("_errors") for r in runs if "_errors" in r["methods"]]
    return dict(seeds=[r["seed"] for r in runs], per_seed=runs,
                errors=dict(wrongly_cleared=[e for x in errs for e in x["wrongly_cleared"]],
                            wrongly_flagged=[e for x in errs for e in x["wrongly_flagged"]]))


def combine30() -> dict:
    """Seeds 1-10 (stage10_evaluation.json) + 11-30 (stage10_extra.json): summary, key test, Wilcoxon, per-seed counts,
    and the pre-registered rule (bound holds on >= 29 of 30 seeds at each alpha)."""
    a = json.loads((OUT / "stage10_evaluation.json").read_text()); b = json.loads((OUT / "stage10_extra.json").read_text())
    runs = a["per_seed"] + b["per_seed"]
    assert sorted(r["seed"] for r in runs) == list(range(1, 31)), "need seeds 1-30"
    kt = key_test(runs)
    need = int(np.ceil((1 - C.DELTA) * len(runs)))
    rule = {k: dict(seeds_within=int(round(v["share_seeds_within"] * len(runs))), needed=need,
                    passes=bool(round(v["share_seeds_within"] * len(runs)) >= need))
            for k, v in kt.items() if k.startswith(("M3_weighted+risk@", "M3_plain+risk@"))}
    g = lambda k, m: [x["methods"][k][m] for x in runs]  # noqa: E731
    W = {f"{a_} vs {b_}, {m}": E.wilcoxon(g(a_, m), g(b_, m))
         for a_, b_, m in (("M3_weighted", "M4", "link_f1"), ("M3_weighted", "M2", "link_f1"),
                           ("M3_weighted", "M4", "false_clear"), ("M3_weighted", "M2", "false_clear"),
                           ("M3_weighted+risk@0.01", "M4", "false_clear"), ("M3_weighted+risk@0.01", "M2", "false_clear"),
                           ("M3_weighted+risk@0.01", "M3_weighted", "false_clear"))}
    per_seed = {k: [dict(seed=x["seed"], false_clear=x["methods"][k]["false_clear"],
                         itc_wrongly_cleared=x["methods"][k]["itc_wrongly_cleared"], risk=x["methods"][k]["risk"])
                    for x in sorted(runs, key=lambda r: r["seed"])]
                for k in ("M3_weighted+risk@0.01", "M3_plain+risk@0.01", "M2", "M4")}
    return dict(seeds=list(range(1, 31)), summary=summarise(runs), key_test=kt, rule=rule,
                all_pass=all(v["passes"] for v in rule.values()), wilcoxon=W, per_seed_counts=per_seed)


def stage_ablation(workers=1) -> dict:
    """Part 10.5 ablation 5: each feature group removed (retrained, recalibrated, re-thresholded on the same seeds)."""
    out = {}
    cal_sets = [data(s) for s in SEEDS["calibration"]]
    for gname, gcols in features.GROUPS.items():
        cols = [c for c in features.FEATURES if c not in gcols]
        clf = trained_models(cols)["M3_weighted"]
        cb = fit_calibrators(cal_sets, clf, cols)[C.CALIBRATOR]
        thr, _, _ = thresholds_on(cal_sets, clf, cb, cols)
        runs = _pool(_ablation_seed, [(s, cols, clf, cb, thr) for s in SEEDS["test"]], workers)
        out[f"without_{gname}"] = summarise(runs)
    return out


def _ablation_seed(job):
    s, cols, clf, cb, thr = job
    D = data(s); dec = decide(D, clf, cb, cols=cols); res = {}
    res["M3_weighted"] = row_metrics(D, dec["links"], dec["sb"], dec["sg"], np.ones(len(D["B"]), bool))
    for al in ("0.01", "0.05"):
        res[f"M3_weighted+risk@{al}"] = row_metrics(D, dec["links"], dec["sb"], dec["sg"], dec["conf"] >= thr[al]["threshold"])
    return dict(seed=s, methods=res)


def stage_sweeps(workers=1) -> dict:
    """Part 10.6: noise sweep (not retrained: a distribution shift), hard-case sweep (one at a time), recurring sweep."""
    models, cals, st4 = setup_eval()
    sweeps = {}
    off = dict(credit_debit=False, grouped=False, reused_numbers=False)
    configs = {f"noise_x{s}": dict(DISC_SCALE=s, NOISE={k: min(v * s, 0.95) for k, v in C.NOISE.items()}) for s in C.NOISE_SWEEP}
    configs["hard_none"] = dict(HARD=off)
    for h in off:
        configs[f"hard_only_{h}"] = dict(HARD=dict(off, **{h: True}))
    configs["hard_all"] = dict(HARD={k: True for k in off})
    for share in (0.0, 0.25, 0.5, 0.75):
        configs[f"recurring_{share}"] = dict(RECURRING_SHARE=share)
    for name, cfg in configs.items():
        runs = _pool(eval_seed, [(s, cfg, models, cals, st4, ("baselines",)) for s in SEEDS["test"]], workers)
        sweeps[name] = dict(cfg=cfg, summary=summarise(runs), key_test=key_test(runs))
    return sweeps


# ---------------------------------------------------------------- figures
def figures(st4: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, x in st4.items():
        c = x["calibration_check_on_tuning_seed"]
        for k, ls in (("raw", ":"), (C.CALIBRATOR, "-")):
            rel = c[f"reliability_{k}"]
            ax[0].plot([b["mean_p"] for b in rel], [b["freq"] for b in rel], ls, marker="o", ms=3, label=f"{name} {k}")
        cur = x["coverage_risk_curve_calibration"]
        ax[1].plot([p["coverage"] for p in cur], [100 * p["risk"] for p in cur], label=name)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_xlabel("predicted probability"); ax[0].set_ylabel("observed frequency")
    ax[0].set_title("Reliability (tuning seed)"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("coverage (share auto-resolved)"); ax[1].set_ylabel("observed risk (%)")
    ax[1].set_title("Coverage-risk (calibration seeds)"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_calibration_coverage_risk.png", dpi=150); plt.close(fig)


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))


def main():
    global SEEDS, TRIALS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", help="all | 3 | 4 | 10 | 10extra | combine30 | ablation | sweeps | figures")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        SEEDS, TRIALS, OUT = SMOKE, 2, ROOT / "results" / "gst_recon_smoke"
    OUT.mkdir(parents=True, exist_ok=True)
    write("provenance.json", provenance())
    st = a.stage
    if st in ("3", "all"):
        r = stage3(); write("stage3_model.json", r)
        print("stage 3:", json.dumps(dict(serial_only={k: round(v["f1"], 4) for k, v in r["serial_only"].items()},
                                          f1={k: round(v["f1"], 4) for k, v in r["link_tuning_seed"].items()},
                                          check=r["check_f1_above_baselines"]), default=float), flush=True)
    if st in ("4", "all"):
        r = stage4(trained_models()); write("stage4_calibration_risk.json", r)
        for name, x in r.items():
            c = x["calibration_check_on_tuning_seed"]
            print("stage 4:", name, {k: round(v, 5) for k, v in c.items() if not k.startswith("reliability")},
                  {al: t["threshold"] for al, t in x["thresholds"].items()}, flush=True)
    if st in ("figures", "4", "all"):
        figures(json.loads((OUT / "stage4_calibration_risk.json").read_text()))
    if st in ("10", "all"):
        r = stage10(a.workers); write("stage10_evaluation.json", r)
        print("stage 10 key test:", json.dumps(r["key_test"], default=float)[:2000], flush=True)
    if st == "10extra":
        r = stage10_extra(a.workers); write("stage10_extra.json", r)
        print("stage 10extra seeds:", r["seeds"], flush=True)
    if st in ("10extra", "combine30") and (OUT / "stage10_extra.json").exists():
        r = combine30(); write("stage10_30seeds.json", r)
        print("30 seeds rule:", json.dumps(r["rule"]), "all pass:", r["all_pass"], flush=True)
    if st in ("ablation", "all"):
        write("stage10_ablation_feature_groups.json", stage_ablation(a.workers))
    if st in ("sweeps", "all"):
        write("stage10_sweeps.json", stage_sweeps(a.workers))


if __name__ == "__main__":
    main()
