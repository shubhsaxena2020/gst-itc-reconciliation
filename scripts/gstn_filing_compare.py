"""Compare the generator's supplier-filing assumptions with GSTN's published return-filing statistics (study
protocol, Part 11.5: compare real-world rates with the generator's assumed rates).

Source: GSTN, "GST Statistics" (gst.gov.in/download/gststatistics), as published by India Data Portal under the Open
Data Commons Attribution License (ODC-By 1.0): GSTR-1 and GSTR-3B return-filing statistics, monthly, by state.
Downloaded BY HAND (the portals block automated clients) into a scratch folder; not redistributed.

    python scripts/gstn_filing_compare.py --raw <dir> --out results/gstn_filing
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
URLS = {
    "gstr1": "https://ckandev.indiadataportal.com/dataset/6b278093-4374-4b75-a147-b972ae168804/resource/"
             "a9f0078c-4c8a-4bd8-ac84-5e209d9925da/download/gstr1-return-filing-statistics.csv",
    "gstr3b": "https://ckandev.indiadataportal.com/dataset/6b278093-4374-4b75-a147-b972ae168804/resource/"
              "8cbeaef1-d15f-4c65-9663-af82278c0cbe/download/gstr3b-return-filing-statistics.csv",
}


def national(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().replace(" ", "_"): c for c in df.columns}
    pick = lambda *names: next(cols[n] for n in names if n in cols)  # noqa: E731
    d = pd.DataFrame(dict(date=pd.to_datetime(df[pick("date")]),
                          eligible=pd.to_numeric(df[pick("eligible_tax_payers", "no_of_tax_payers_eligible_to_file")], errors="coerce"),
                          on_time=pd.to_numeric(df[[c for c in df.columns if "by due" in c.lower() or "by_due" in c.lower()][0]], errors="coerce"),
                          late=pd.to_numeric(df[[c for c in df.columns if "after due" in c.lower() or "after_due" in c.lower()][0]], errors="coerce")))
    g = d.groupby("date")[["eligible", "on_time", "late"]].sum()
    g["not_filed_share"] = 1 - (g.on_time + g.late) / g.eligible
    g["late_share"] = g.late / g.eligible
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="results/gstn_filing")
    a = ap.parse_args()
    raw, out = Path(a.raw), ROOT / a.out
    raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    from gst_recon import config as C
    res = dict(source="GSTN GST Statistics via India Data Portal (ODC-By 1.0); https://www.gst.gov.in/download/gststatistics",
               generator=dict(habitual_non_filer_share=C.NON_FILER_SHARE, non_filer_omit=C.NON_FILER_OMIT,
                              random_missing=C.DISCREPANCY["missing_random"],
                              implied_invoice_missing=C.NON_FILER_SHARE * C.NON_FILER_OMIT + C.DISCREPANCY["missing_random"]),
               returns={})
    for k, url in URLS.items():
        f = raw / f"{k}.csv"
        if not f.exists():
            # The portals block automated downloads, so this script never fetches: download the two CSVs by hand in a
            # browser (gst.gov.in/download/gststatistics, or the India Data Portal pages below) and save them as
            # <raw>/gstr1.csv and <raw>/gstr3b.csv.
            raise SystemExit(f"missing {f}: download it by hand from {url} (or gst.gov.in/download/gststatistics)")
        g = national(pd.read_csv(f))
        g = g[g.eligible > 0]
        recent = g[g.index >= g.index.max() - pd.DateOffset(months=11)]
        res["returns"][k] = dict(
            months=len(g), first=str(g.index.min().date()), last=str(g.index.max().date()),
            not_filed_last12_mean=float(recent.not_filed_share.mean()), late_last12_mean=float(recent.late_share.mean()),
            not_filed_all_mean=float(g.not_filed_share.mean()),
            not_filed_by_year={str(y): float(v) for y, v in g.not_filed_share.groupby(g.index.year).mean().items()},
            eligible_last=int(g.eligible.iloc[-1]))
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
