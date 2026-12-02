"""External validation on an independently built benchmark.

Dataset: "Fuzzy Invoice Reconciliation" by abishek9324 on Kaggle (MIT licence),
https://www.kaggle.com/datasets/abishek9324/fuzzy-invoice-reconciliation
Download it with:  kaggle datasets download abishek9324/fuzzy-invoice-reconciliation -p <dir> --unzip

Three ways of using the proposed pipeline are compared over random vendor splits
(train / calibration / test vendors, so no vendor appears in two roles):
  zero_shot   model, calibration and certificate built only on OUR generator (medium noise)
  recertified same model, threshold re-certified on the calibration vendors of this dataset
  in_domain   scorer retrained on the training vendors, certified on the calibration vendors
plus the four baselines, all scored on the test vendors.

python scripts/external.py --data <dir>/data --out results/external.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.experiment import RiskLayer, _assign, _concat_pr, _featurize, _oof_assign  # noqa: E402
from gstrecon.features import build  # noqa: E402
from gstrecon.generate import Case, make_cases  # noqa: E402
from gstrecon.matchers import FellegiSunter, PairScorer, exact_key, fuzzy, one_to_one, rule_based  # noqa: E402

ALPHAS = [0.001, 0.0025, 0.005, 0.01, 0.02]


def load_case(data: Path) -> Case:
    pr = pd.read_csv(data / "purchase_register.csv")
    g = pd.read_csv(data / "gstr2b_filed.csv")
    gt = pd.read_csv(data / "ground_truth_matches.csv")

    def conv(df, id_col):
        out = pd.DataFrame({
            "rid": df[id_col], "supplier_gstin": df["vendor_gstin"].astype(str), "inv_no": df["invoice_number"].astype(str),
            "inv_date": pd.to_datetime(df["invoice_date"]).dt.date, "taxable": df["taxable_value"].astype(float),
            "igst": df["tax_amount"].astype(float), "cgst": 0.0, "sgst": 0.0,
            "rate": (df["tax_amount"] / df["taxable_value"] * 100).round(0).astype(int),
        })
        out["doc_type"] = np.where(out["rid"].astype(str).str.startswith("GX"), "CRN", "INV")
        out["itc"] = out["igst"].round(2); out["total"] = df["total_value"].astype(float)
        return out

    P, B = conv(pr, "pr_id"), conv(g, "gstr2b_id")
    bidx = {r: k for k, r in enumerate(B["rid"])}
    t = gt.dropna(subset=["pr_id"]).set_index("pr_id")
    kinds = P["rid"].map(t["match_type"]).fillna("unknown")
    partner = P["rid"].map(t["gstr2b_id"])
    # a credit note that nets two invoices is not a one-to-one match: it must be referred
    P["true_2b"] = [bidx.get(p, -1) if (isinstance(p, str) and k != "credit_note_agg_n_to_1") else -1
                    for p, k in zip(partner, kinds)]
    P["kind"] = np.where(kinds.str.startswith("unmatched"), "missing",
                         np.where(kinds == "credit_note_agg_n_to_1", "consolidated", np.where(P["true_2b"] >= 0, "match", kinds)))
    P["source_kind"] = kinds.values
    P["noise"] = ""; P["counterpart"] = -1
    return Case("ext", "NA", (2026, 4), P.drop(columns=["rid"]), B.drop(columns=["rid"]),
                meta=dict(vendor=P["supplier_gstin"].tolist()))


def subset_metrics(pr, a, clear, rows):
    return metrics(pr.iloc[rows].reset_index(drop=True), a[rows], clear[rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/external.json")
    ap.add_argument("--splits", type=int, default=10)
    a = ap.parse_args()
    case = load_case(Path(a.data))
    pr, b2b, feats = build(case)
    pr["case"] = "ext"
    vendors = np.array(sorted(set(case.pr["supplier_gstin"])))
    vend_of_row = case.pr["supplier_gstin"].to_numpy()
    print("PR rows", len(pr), "2B rows", len(b2b), "pairs", len(feats), "clearable", int((pr.true_2b >= 0).sum()),
          "| candidate recall", round(feats[feats.y == 1].i.nunique() / max((pr.true_2b >= 0).sum(), 1), 4), flush=True)

    # ---- zero-shot model from our generator (medium noise): train / OOF calibration / certification cases
    tr = _featurize(make_cases("tr", 25, 700_000, "medium")); ca = _featurize(make_cases("ca", 20, 700_300, "medium"))
    gr = _featurize(make_cases("gr", 10, 700_900, "medium"))  # unlabelled: sets the zero-shot threshold grid
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    tr_pr, ca_pr, gr_pr = _concat_pr(tr), _concat_pr(ca), _concat_pr(gr)
    tr_a, tr_raw = _oof_assign(tr, 0)
    gen_scorer = PairScorer(seed=0).fit(ftr)
    ca_a, ca_raw = _assign(ca, gen_scorer); gr_a, gr_raw = _assign(gr, gen_scorer)
    ext_sc = gen_scorer.predict(feats)
    ext_a, ext_raw = one_to_one(feats, ext_sc, len(pr), len(b2b))

    # baselines on the whole external case (decisions are per row, scored on test vendors below)
    base = {}
    for name, fn in [("exact_key", exact_key), ("rule_based", rule_based), ("fuzzy", fuzzy)]:
        aa, _ = fn(feats, len(pr), len(b2b)); base[name] = (aa, aa >= 0)
    fs = FellegiSunter().fit(feats); fa, fsc = one_to_one(feats, fs.posterior(feats), len(pr), len(b2b))
    base["fellegi_sunter"] = (fa, (fa >= 0) & (fsc >= 0.5))
    base["ml_argmax_zero_shot"] = (ext_a, (ext_a >= 0) & (ext_raw >= 0.5))

    rng = np.random.default_rng(0)
    out = dict(n_pr=len(pr), n_2b=len(b2b), n_clearable=int((pr.true_2b >= 0).sum()), splits=[],
               source_kinds=case.pr["source_kind"].value_counts().to_dict(),
               gstin_valid_share=float(pr["gstin_ok"].mean()))
    for s in range(a.splits):
        perm = rng.permutation(vendors); k1, k2 = len(perm) // 3, 2 * len(perm) // 3
        role = {v: ("train" if i < k1 else "cal" if i < k2 else "test") for i, v in enumerate(perm)}
        r_of = np.array([role[v] for v in vend_of_row])
        cal_rows, test_rows, train_rows = np.where(r_of == "cal")[0], np.where(r_of == "test")[0], np.where(r_of == "train")[0]
        res = dict(split=s, methods={})
        for name, (aa, cl) in base.items():
            res["methods"][name] = subset_metrics(pr, aa, cl, test_rows)
        cal_pr = pr.iloc[cal_rows].reset_index(drop=True)
        for alpha in ALPHAS:
            # zero-shot: certificate from our generator's calibration cases
            lay = RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
            lay.certify(ca_pr, ca_a, ca_raw, alpha)
            res["methods"][f"zero_shot_a{alpha}"] = subset_metrics(pr, ext_a, lay.decide(pr, ext_a, ext_raw), test_rows)
            # re-certified on this dataset's calibration vendors; grid from the training vendors' rows (labels unused)
            lay.grid_from(pr.iloc[train_rows].reset_index(drop=True), ext_a[train_rows], ext_raw[train_rows])
            lay.certify(cal_pr, ext_a[cal_rows], ext_raw[cal_rows], alpha)
            res["methods"][f"recertified_a{alpha}"] = subset_metrics(pr, ext_a, lay.decide(pr, ext_a, ext_raw), test_rows)
        # in-domain: retrain the scorer on training vendors' pairs (labels from this dataset)
        ftr_ext = feats[np.isin(feats["i"].to_numpy(), train_rows)]
        sc = PairScorer(seed=s).fit(ftr_ext)
        ia, iraw = one_to_one(feats, sc.predict(feats), len(pr), len(b2b))
        # out-of-fold style calibration/grid from the training vendors themselves (2 folds by vendor)
        tv = np.array([v for v in perm[:k1]]); half = set(tv[: len(tv) // 2])
        oof_a = np.full(len(pr), -1); oof_raw = np.zeros(len(pr))
        for part in (half, set(tv) - half):
            fit_rows = [i for i in train_rows if vend_of_row[i] not in part]
            m = PairScorer(seed=s).fit(feats[np.isin(feats["i"].to_numpy(), fit_rows)])
            pa, praw = one_to_one(feats, m.predict(feats), len(pr), len(b2b))
            hold = [i for i in train_rows if vend_of_row[i] in part]
            oof_a[hold], oof_raw[hold] = pa[hold], praw[hold]
        tr_pr_ext = pr.iloc[train_rows].reset_index(drop=True)
        for alpha in ALPHAS:
            lay = RiskLayer(tr_pr_ext, oof_a[train_rows], oof_raw[train_rows])
            # training vendors are in-sample for this scorer, so the grid comes from the deployment (test) vendors'
            # confidences - their labels are never used to choose the threshold, only to score it
            lay.grid_from(pr.iloc[test_rows].reset_index(drop=True), ia[test_rows], iraw[test_rows])
            lay.certify(cal_pr, ia[cal_rows], iraw[cal_rows], alpha)
            res["methods"][f"in_domain_a{alpha}"] = subset_metrics(pr, ia, lay.decide(pr, ia, iraw), test_rows)
        out["splits"].append(res)
        print(f"split {s}: " + ", ".join(f"{k}=({v['automation']:.3f},{v['fcr']:.4f})" for k, v in res["methods"].items()
                                         if k in ("rule_based", "fuzzy", "zero_shot_a0.01", "recertified_a0.01", "in_domain_a0.01")), flush=True)

    # summary over splits
    keys = out["splits"][0]["methods"].keys()
    out["summary"] = {}
    for k in keys:
        vals = [sp["methods"][k] for sp in out["splits"]]
        alpha = float(k.split("_a")[-1]) if "_a0" in k else None
        out["summary"][k] = dict(
            automation=float(np.mean([v["automation"] for v in vals])), fcr=float(np.mean([v["fcr"] for v in vals])),
            recall=float(np.mean([v["recall"] for v in vals])), value_fcr=float(np.mean([v["value_fcr"] for v in vals])),
            violations=(int(sum(v["fcr"] > alpha for v in vals)) if alpha else None), splits=len(vals))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    for k, v in out["summary"].items():
        print(f"{k:28} auto={v['automation']:.3f} fcr={v['fcr']:.4f} recall={v['recall']:.3f} viol={v['violations']}")


if __name__ == "__main__":
    main()
