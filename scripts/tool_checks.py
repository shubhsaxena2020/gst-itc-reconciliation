"""Checks of the SHIPPED tool model (models/recon_model.joblib) on the independent Kaggle benchmark.

1. workflow: the user's re-certification route. The vendors are split in half at random (seed 0). The tool's
   threshold is re-certified (`reconcile certify`) on one half's labelled rows, then the tool runs on the other half
   and is scored against the dataset's ground truth; at alpha = 1%, 0.5% and 0.1%.
2. anonymiser: the tool's decisions on the anonymised files equal those on the original files.

The model is copied to a temporary folder first, so models/ is never modified. Run with the environment that loads the
shipped model: .venv-model/Scripts/python.exe scripts/tool_checks.py --out results/tool_checks.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gstrecon.reconcile as rc  # noqa: E402
from gstrecon.anonymise import anonymise_files  # noqa: E402

EXT = ROOT / "data" / "external" / "fuzzy-invoice-reconciliation"


def labels(pr: pd.DataFrame, g: pd.DataFrame, gt: pd.DataFrame) -> np.ndarray:
    """GSTR-2B row of each register row's genuine one-to-one partner, -1 if none (credit notes netting several
    invoices are not one-to-one and count as 'no single partner', as in the paper)."""
    row_of = {gid: k for k, gid in enumerate(g.gstr2b_id)}
    t = gt[gt.match_type != "credit_note_agg_n_to_1"].dropna(subset=["gstr2b_id"])
    partner = dict(zip(t.pr_id, t.gstr2b_id))
    return np.array([row_of.get(partner.get(p), -1) for p in pr.pr_id])


def score(report: Path, truth: np.ndarray) -> dict:
    r = pd.read_csv(report, encoding="utf-8-sig").sort_values("pr_row")
    clr = (r.decision == "CLEAR").to_numpy(); got = r.gstr2b_row.to_numpy(); t = truth[r.pr_row.to_numpy()]
    false = clr & ((got != t) | (t < 0))
    return dict(n=int(len(r)), cleared=int(clr.sum()), false=int(false.sum()), clearable=int((t >= 0).sum()),
                automation=float(clr.mean()), fcr=float(false.sum() / max(clr.sum(), 1)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/tool_checks.json")
    a = ap.parse_args()
    pr, g, gt = (pd.read_csv(EXT / f) for f in ["purchase_register.csv", "gstr2b_filed.csv", "ground_truth_matches.csv"])
    truth = labels(pr, g, gt)
    model_sha = hashlib.sha256((ROOT / "models" / "recon_model.joblib").read_bytes()).hexdigest()[:16]
    out = dict(model_sha256_16=model_sha, model_family=json.loads((ROOT / "models" / "thresholds.json").read_text()).get("family"),
               workflow={}, anonymiser={})
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); mdir = tmp / "models"; shutil.copytree(ROOT / "models", mdir)
        rc.MODEL = mdir / "recon_model.joblib"  # every certify below rewrites only this copy
        # 1. re-certify on half the vendors, run on the other half
        vend = np.array(sorted(pr.vendor_gstin.unique())); rng = np.random.default_rng(0); rng.shuffle(vend)
        cal_v = set(vend[: len(vend) // 2])
        cal = pr[pr.vendor_gstin.isin(cal_v)]; test = pr[~pr.vendor_gstin.isin(cal_v)]
        cal.to_csv(tmp / "pr_cal.csv", index=False); test.to_csv(tmp / "pr_test.csv", index=False)
        pd.DataFrame({"pr_row": range(len(cal)), "gstr2b_row": truth[cal.index.to_numpy()]}).to_csv(tmp / "lab.csv", index=False)
        b2b = EXT / "gstr2b_filed.csv"; t_test = truth[test.index.to_numpy()]
        for alpha in (0.01, 0.005, 0.001):
            shutil.copy(ROOT / "models" / "recon_model.joblib", mdir / "recon_model.joblib")
            shutil.copy(ROOT / "models" / "thresholds.json", mdir / "thresholds.json")
            rc.certify(str(tmp / "pr_cal.csv"), str(b2b), str(tmp / "lab.csv"), alpha)
            lam = rc.load_model(rc.MODEL)["layer"].lam
            if not np.isfinite(lam):
                out["workflow"][str(alpha)] = dict(certified=False); continue
            rc.run(str(tmp / "pr_test.csv"), str(b2b), str(tmp / f"rep_{alpha}.csv"))
            out["workflow"][str(alpha)] = dict(certified=True, threshold=float(lam), **score(tmp / f"rep_{alpha}.csv", t_test))
        out["workflow"]["split"] = dict(vendors=int(len(vend)), cal_vendors=len(cal_v), cal_rows=int(len(cal)), test_rows=int(len(test)), seed=0)
        # 2. anonymiser: same decisions on anonymised files (shipped threshold)
        shutil.copy(ROOT / "models" / "recon_model.joblib", mdir / "recon_model.joblib")
        shutil.copy(ROOT / "models" / "thresholds.json", mdir / "thresholds.json")
        rc.run(str(EXT / "purchase_register.csv"), str(b2b), str(tmp / "orig.csv"))
        p = anonymise_files(str(EXT / "purchase_register.csv"), str(b2b), str(tmp / "anon"), key="tool-check-key")
        rc.run(p["pr"], p["b2b"], str(tmp / "anon.csv"))
        o = pd.read_csv(tmp / "orig.csv", encoding="utf-8-sig").sort_values("pr_row")
        n = pd.read_csv(tmp / "anon.csv", encoding="utf-8-sig").sort_values("pr_row")
        same = (o.decision.to_numpy() == n.decision.to_numpy()) & (o.gstr2b_row.to_numpy() == n.gstr2b_row.to_numpy())
        out["anonymiser"] = dict(rows=int(len(o)), identical_decisions=int(same.sum()), cleared=int((o.decision == "CLEAR").sum()),
                                 full=score(tmp / "orig.csv", truth))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
