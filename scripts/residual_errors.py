"""Error analysis of the residual false clearances of a model (for backlog item 8: feature ideas).

Generates fresh high-noise test months, runs the model at each certified alpha, and writes every false clearance with
its discrepancy kind, noise tags and the pair features that the model saw, plus a pattern summary.
Usage: python scripts/residual_errors.py --model models/recon_model.joblib --cases 20 --out results/residual_errors
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402
from gstrecon.reconcile import load_model  # noqa: E402

SHOW = ["gstin_eq", "pan_eq", "inv_norm_eq", "inv_sim", "inv_num_logdiff", "taxable_absdiff_log", "taxable_reldiff",
        "itc_absdiff_log", "rate_eq", "date_diff", "doc_eq", "n_cand_pr", "sim_rank", "sim_gap", "n_same_amount"]


def analyse(model_path: str, n_cases: int, seed0: int, noise: str = "high") -> tuple[pd.DataFrame, dict]:
    M = load_model(model_path)
    te = ex._featurize(make_cases("re", n_cases, seed0, noise))
    rows = []
    for c, pr, b2b, f in te:
        a, raw = ex._assign([(c, pr, b2b, f)], M["scorer"])
        conf = M["layer"].conf(pr.assign(case=c.case_id), a, raw)
        for alpha, lam in sorted(M["thresholds"].items()):
            clear = np.isfinite(conf) & (conf >= lam)
            true = pr["true_2b"].to_numpy()
            false = clear & ((a != true) | (true < 0))
            for i in np.where(false)[0]:
                fr = f[(f.i == i) & (f.j == a[i])].iloc[0]
                rows.append(dict(alpha=alpha, case=c.case_id, pr_row=int(i), kind=pr["kind"].iloc[i], noise=pr["noise"].iloc[i],
                                 pr_inv=pr["inv_no"].iloc[i], cleared_to=b2b["inv_no"].iloc[a[i]],
                                 true_partner=(b2b["inv_no"].iloc[true[i]] if true[i] >= 0 else ""),
                                 raw=float(raw[i]), **{k: float(fr[k]) for k in SHOW}))
    df = pd.DataFrame(rows)
    summary = {}
    if len(df):
        for alpha, g in df.groupby("alpha"):
            summary[str(alpha)] = dict(n=int(len(g)), by_kind=g["kind"].value_counts().to_dict(),
                                       same_amount_share=float((g["taxable_absdiff_log"] == 0).mean()),
                                       same_gstin_share=float((g["gstin_eq"] == 1).mean()),
                                       adjacent_number_share=float((g["inv_num_logdiff"] <= np.log1p(2)).mean()),
                                       median_date_gap=float(g["date_diff"].median()))
    return df, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/recon_model.joblib")
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=2_900_000)
    ap.add_argument("--out", default="results/residual_errors")
    a = ap.parse_args()
    df, summary = analyse(a.model, a.cases, a.seed0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "false_clearances.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
