"""CV-only diagnostics of the shipped (re-tuned HGB) configuration on the tool's own TRAINING months. No test months.

Months: the tool's 50 training months (generator seeds 950,000-950,049, high noise) - the months the shipped model was
trained on. Out-of-fold scores: 5-fold by month with the shipped parameters (models/thresholds.json). Calibration:
Platt fitted on the other folds' out-of-fold scores, applied to the held fold (cross-fitted). Reported:
  - reliability: calibrated probability vs observed share correct, in bins (figure + table);
  - at the shipped 0.1% threshold (applied to the cross-fitted probabilities; fold models differ from the shipped model,
    so this is indicative): cleared and wrongly cleared entries by discrepancy kind and by supplier size.
Usage: python scripts/cv_diagnostics.py --out results/cv_diagnostics [--months 50]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.models import scorer_factory  # noqa: E402
from gstrecon.risk import make_calibrator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cv_diagnostics")
    ap.add_argument("--months", type=int, default=50)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    th = json.loads((ROOT / "models" / "thresholds.json").read_text())
    params, lam = th["params"], float(th["thresholds"]["0.001"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = ex._featurize(make_cases("tr", a.months, 950_000, "high"))
    ex.PairScorer = scorer_factory(th.get("family", "hgb"), params)
    oof_a, oof_raw = ex._oof_assign(tr, 0, folds=a.folds)
    pr = ex._concat_pr(tr)
    ok = oof_a >= 0
    correct = ex._correct(pr, oof_a)
    # cross-fitted Platt: calibrate each month's scores with a calibrator fitted on the other folds' months
    cases = pr["case"].to_numpy(); ids = np.unique(cases)
    rng = np.random.default_rng(1); rng.shuffle(ids); parts = np.array_split(ids, a.folds)
    prob = np.zeros(len(pr))
    for part in parts:
        hold = np.isin(cases, part)
        cb = make_calibrator(th.get("calibration", "platt")).fit(oof_raw[ok & ~hold], correct[ok & ~hold])
        prob[hold & ok] = cb(oof_raw[hold & ok])
    # reliability
    bins = [0, 0.5, 0.9, 0.99, 0.999, 0.9999, 1.0000001]
    rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ok & (prob >= lo) & (prob < hi)
        if m.sum():
            rel.append(dict(bin=f"[{lo:g}, {min(hi, 1):g}{')' if hi <= 1 else ']'}", n=int(m.sum()),
                            mean_prob=float(prob[m].mean()), share_correct=float(correct[m].mean())))
    # at the shipped 0.1% threshold
    clear = ok & (prob >= lam)
    wrong = clear & ~correct
    pr = pr.assign(clear=clear, wrong=wrong)
    size = pr.groupby(["case", "supplier_gstin"])["inv_no"].transform("size")
    pr["supplier_size"] = pd.cut(size, [0, 1, 5, 20, 10**6], labels=["1", "2-5", "6-20", ">20"]).astype(str)
    by_kind = pr.groupby("kind").agg(entries=("clear", "size"), cleared=("clear", "sum"), wrong=("wrong", "sum"))
    by_size = pr.groupby("supplier_size").agg(entries=("clear", "size"), cleared=("clear", "sum"), wrong=("wrong", "sum"))
    for t in (by_kind, by_size):
        t["cleared_%"] = (100 * t.cleared / t.entries).round(1)
    S = dict(months=a.months, seeds=[950_000, 950_000 + a.months - 1], folds=a.folds, params=params, threshold_0_001=lam,
             entries=int(len(pr)), cleared=int(clear.sum()), wrong=int(wrong.sum()),
             fcr=float(wrong.sum() / max(clear.sum(), 1)), automation=float(clear.mean()), reliability=rel,
             by_kind=by_kind.reset_index().to_dict("records"), by_supplier_size=by_size.reset_index().to_dict("records"),
             wrong_examples=pr.loc[wrong, ["case", "supplier_gstin", "inv_no", "kind", "noise"]].head(20).to_dict("records"))
    (out / "cv_diagnostics.json").write_text(json.dumps(S, indent=1, default=str))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    err_p = 1 - prob[ok]; err_o = ~correct[ok]
    edges = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (err_p >= lo) & (err_p < hi)
        if m.sum() >= 20:
            xs.append(err_p[m].mean()); ys.append(max(err_o[m].mean(), 1e-5)); ns.append(int(m.sum()))
    ax.plot([1e-6, 1], [1e-6, 1], "--", color="grey", lw=1, label="perfect calibration")
    ax.plot(xs, ys, "o-", ms=4, label="cross-fitted Platt (bins with >= 20 pairs)")
    for x, y, n in zip(xs, ys, ns):
        ax.annotate(f"{n:,}", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.axvline(1 - lam, color="tab:red", lw=1, ls=":", label="0.1% threshold")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-6, 1); ax.set_ylim(5e-6, 1)
    ax.set_xlabel("predicted error, 1 - p"); ax.set_ylabel("observed error rate (0 drawn at 1e-5)")
    ax.set_title(f"Calibration on {a.months} training months (out of fold)", fontsize=9); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "reliability_cv.png", dpi=160); plt.close(fig)
    print(json.dumps({k: S[k] for k in ("entries", "cleared", "wrong", "fcr", "automation")}))
    print(by_kind.to_string()); print(by_size.to_string())


if __name__ == "__main__":
    main()
