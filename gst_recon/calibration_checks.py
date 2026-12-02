"""Two checks on the CALIBRATION side only (no test seed is read):

(a) Which calibrator to ship for the rupee-weighted model: isotonic, Platt or none, chosen by leave-one-seed-out over
    the five calibration seeds (fit on four, score log-loss / ECE / Brier on the fifth). The tuning seed's ECE check in
    stage 4 disagreed between models, so the choice is made here on calibration data alone.
(b) How stable the risk-controlled threshold is: 30 bootstrap replicates of the calibration rows, resampling whole
    suppliers within each seed (protocol 8.3: supplier-level resampling), re-choosing the threshold for every alpha.
    Decisions (links, statuses, confidences) are those of the shipped calibrator; only the calibration sample varies.

    python -m gst_recon.calibration_checks       -> results/gst_recon/calibration_checks.json
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from . import config as C, evaluate as E, model as M, risk as R  # noqa: E402
from . import run_experiments as RX  # noqa: E402

N_BOOT = 30
BOOT_SEED = 20261130  # resampling seed (not a generator seed)


def _ll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    models = RX.trained_models()
    cal = [RX.data(s) for s in C.SEEDS["calibration"]]
    out = {"seeds_used": dict(train=C.SEEDS["train"], calibration=C.SEEDS["calibration"]), "test_seeds_read": False}
    # (a) leave-one-seed-out calibrator comparison, both models
    out["calibrator_choice"] = {}
    for name, clf in models.items():
        S = [clf.predict_proba(RX.X(D))[:, 1] for D in cal]; Y = [D["y"] for D in cal]
        res = {k: dict(logloss=[], ece=[], brier=[]) for k in ("none", "isotonic", "platt")}
        for k in range(len(cal)):
            s_fit = np.concatenate([S[i] for i in range(len(cal)) if i != k]); y_fit = np.concatenate([Y[i] for i in range(len(cal)) if i != k])
            for kind in res:
                p = S[k] if kind == "none" else M.Calibrated(kind).fit(s_fit, y_fit)(S[k])
                res[kind]["logloss"].append(_ll(p, Y[k])); res[kind]["ece"].append(E.ece(p, Y[k], C.ECE_BINS))
                res[kind]["brier"].append(E.brier(p, Y[k]))
        summ = {kind: {m: float(np.mean(v)) for m, v in d.items()} for kind, d in res.items()}
        out["calibrator_choice"][name] = dict(leave_one_seed_out=summ, per_seed=res,
                                              best_by_logloss=min(summ, key=lambda x: summ[x]["logloss"]),
                                              best_by_ece=min(summ, key=lambda x: summ[x]["ece"]))
    # (b) bootstrap of the threshold (shipped calibrator, weighted model)
    clf = models["M3_weighted"]
    cb = RX.fit_calibrators(cal, clf)[C.CALIBRATOR]
    dec = [RX.decide(D, clf, cb) for D in cal]
    rng = np.random.default_rng(BOOT_SEED)
    boot = {str(a): [] for a in C.ALPHAS}; ucb_floor = []
    for b in range(N_BOOT):
        conf, ok, exc = [], [], []
        for D, x in zip(cal, dec):
            sup = D["B"]["gstin_c"].to_numpy(); us = np.unique(sup)
            pick = rng.choice(us, size=len(us), replace=True)
            idx = np.concatenate([np.flatnonzero(sup == s) for s in pick])
            conf.append(x["conf"][idx]); ok.append(x["sb"][idx] == "ok"); exc.append(x["is_exc"][idx])
        conf, ok, exc = np.concatenate(conf), np.concatenate(ok), np.concatenate(exc)
        for a in C.ALPHAS:
            boot[str(a)].append(R.choose_threshold(conf, ok, exc, a)["threshold"])
        t0 = R.grid()[-1]; ao = (conf >= t0) & ok
        ucb_floor.append(dict(n=int(ao.sum()), k=int((ao & exc).sum()), ucb=R.ucb(int((ao & exc).sum()), int(ao.sum()), C.DELTA)))
    out["threshold_bootstrap"] = dict(
        replicates=N_BOOT, resampling="suppliers within each calibration seed, with replacement",
        thresholds={a: dict(values=v, distinct=sorted(set(v)), certified=int(np.isfinite(v).sum())) for a, v in boot.items()},
        bound_at_grid_floor=dict(ucb_min=min(u["ucb"] for u in ucb_floor), ucb_max=max(u["ucb"] for u in ucb_floor),
                                 ucb_median=float(np.median([u["ucb"] for u in ucb_floor])), per_replicate=ucb_floor))
    path = RX.OUT / "calibration_checks.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: (v if k != "threshold_bootstrap" else {a: x["distinct"] for a, x in v["thresholds"].items()})
                      for k, v in out.items() if k != "calibrator_choice"}, default=float))
    for name, x in out["calibrator_choice"].items():
        print(name, {k: {m: round(v, 6) for m, v in d.items()} for k, d in x["leave_one_seed_out"].items()},
              "best by log-loss:", x["best_by_logloss"], "by ECE:", x["best_by_ece"])
    bf = out["threshold_bootstrap"]["bound_at_grid_floor"]
    print("CP bound at t = 0.5 over replicates: min %.4f median %.4f max %.4f" % (bf["ucb_min"], bf["ucb_median"], bf["ucb_max"]))


if __name__ == "__main__":
    main()
