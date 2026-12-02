"""Synthetic files in the layouts a firm would hand over, built from the generator (no real data).

GSTR-2B: portal JSON (v3.0 layout with per-line `items`, v4.0 layout with document totals) and the Excel download
(one sheet per table, title rows, two-row header with merged group cells). Purchase registers: a Tally-style CSV
(report title rows, voucher and supplier invoice columns, Indian digit grouping, dd-mm-yyyy dates, credit notes in
brackets) and a Busy-style Excel sheet. Each GSTR-2B file also carries amendments (B2BA, CDNRA): one replaces an
invoice in the same file, one refers to an earlier period.

Usage: python scripts/make_fixtures.py [--out tests/fixtures]
The register and portal layouts follow the documented GSTR-2B keys and table names (NOTES.md, "Real-file formats");
the Tally/Busy column names are common examples, not a copy of either product's export.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gstrecon.generate import make_case  # noqa: E402

FIXTURE_CASE = dict(case_id="fx", seed=4_242_424, noise="medium", n_suppliers=12)


def fixture_case():
    return make_case(FIXTURE_CASE["case_id"], FIXTURE_CASE["seed"], FIXTURE_CASE["noise"], n_suppliers=FIXTURE_CASE["n_suppliers"])


def _dmy(d) -> str:
    return pd.Timestamp(d).strftime("%d-%m-%Y")


def amendments(b2b: pd.DataFrame) -> dict:
    """Deterministic amendment plan: the first invoice is amended in the same file (value +100), plus one amendment of
    an invoice from an earlier period, and the first credit note (if any) is amended in the same file."""
    inv = b2b[b2b.doc_type == "INV"]; crn = b2b[b2b.doc_type == "CRN"]
    plan = dict(same=inv.index[0], earlier=dict(gstin=inv.iloc[1]["supplier_gstin"], oinum="OLD/0001", inum="OLD/0001-A"))
    plan["note"] = crn.index[0] if len(crn) else None
    return plan


def expected_after_amendments(b2b: pd.DataFrame) -> pd.DataFrame:
    """What a reader should return for the 2B files written below (internal sign convention: credit notes negative)."""
    plan = amendments(b2b); out = b2b.copy()
    for idx in [plan["same"]] + ([plan["note"]] if plan["note"] is not None else []):
        r = out.loc[idx]; sign = -1 if r.doc_type == "CRN" else 1
        out.loc[idx, "taxable"] = r.taxable + sign * 100.0
        k = "igst" if abs(r.igst) > 0 else "cgst"
        add = round(100.0 * r.rate / 100, 2) if k == "igst" else round(50.0 * r.rate / 100, 2)
        out.loc[idx, k] = r[k] + sign * add
        if k == "cgst":
            out.loc[idx, "sgst"] = r.sgst + sign * add
    e = plan["earlier"]; base = b2b.iloc[1]
    extra = dict(base.to_dict(), supplier_gstin=e["gstin"], inv_no=e["inum"], taxable=1000.0, rate=18,
                 igst=180.0 if abs(base.igst) > 0 else 0.0, cgst=0.0 if abs(base.igst) > 0 else 90.0,
                 sgst=0.0 if abs(base.igst) > 0 else 90.0, doc_type="INV")
    return pd.concat([out, pd.DataFrame([extra])], ignore_index=True)


def _rows_with_amendments(b2b: pd.DataFrame) -> list[dict]:
    """One record per 2B line, in portal terms (positive amounts; note type C/D), with its section."""
    plan = amendments(b2b); exp = expected_after_amendments(b2b)
    recs = []
    for idx, r in b2b.iterrows():
        sec = "cdnr" if r.doc_type in ("CRN", "DBN") else "b2b"
        recs.append(dict(sec=sec, r=r, orig=""))
        if idx in (plan["same"], plan["note"]):
            recs.append(dict(sec=sec + "a" if sec == "cdnr" else "b2ba", r=exp.loc[idx], orig=r.inv_no))
    recs.append(dict(sec="b2ba", r=exp.iloc[-1], orig=plan["earlier"]["oinum"]))
    return recs


def write_2b_json(b2b: pd.DataFrame, path, layout: str = "v3") -> Path:
    docdata = {}
    for rec in _rows_with_amendments(b2b):
        r, sec = rec["r"], rec["sec"]; note = sec.startswith("cdnr")
        amt = dict(txval=round(abs(r.taxable), 2), igst=round(abs(r.igst), 2), cgst=round(abs(r.cgst), 2),
                   sgst=round(abs(r.sgst), 2), cess=0)
        doc = {("ntnum" if note else "inum"): r.inv_no, "dt": _dmy(r.inv_date),
               "val": round(abs(r.taxable) + abs(r.igst) + abs(r.cgst) + abs(r.sgst), 2), "pos": r.supplier_gstin[:2],
               "rev": "N", "itcavl": "Y", "rsn": "", "diffprcnt": 1}
        if note:
            doc.update(typ="C" if r.doc_type == "CRN" else "D", suptyp="R")
        else:
            doc["typ"] = "R"
        if rec["orig"]:
            doc.update({("ontnum" if note else "oinum"): rec["orig"], ("ontdt" if note else "oidt"): _dmy(r.inv_date)})
            if note:
                doc["onttyp"] = doc["typ"]
        if layout == "v3":
            doc["items"] = [dict(num=1, rt=int(r.rate), **amt)]
        else:
            doc.update(amt)
        sups = docdata.setdefault(sec, [])
        sup = next((s for s in sups if s["ctin"] == r.supplier_gstin), None)
        if sup is None:
            sup = dict(ctin=r.supplier_gstin, trdnm="SUPPLIER", supfildt="11-05-2026", supprd="042026"); sups.append(sup)
        sup.setdefault("nt" if note else "inv", []).append(doc)
    payload = dict(chksum="", data=dict(gstin="09AAAAA0000A1Z5", rtnprd="042026", version="1.0", gendt="14-05-2026",
                                         docdata=docdata))
    Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return Path(path)


TWO_B_HEADERS = {  # sheet -> (group row, label row); merged group cells are written once and left blank to the right
    "b2b": (["GSTIN of supplier", "Trade/Legal name", "Invoice details", "", "", "", "Place of supply",
             "Supply Attract Reverse Charge", "Taxable Value (₹)", "Tax Amount", "", "", "", "GSTR-1/IFF/GSTR-5 Period",
             "GSTR-1/IFF/GSTR-5 Filing Date", "ITC Availability", "Reason", "Applicable % of Tax Rate"],
            ["", "", "Invoice number", "Invoice type", "Invoice Date", "Invoice Value(₹)", "", "", "",
             "Integrated Tax(₹)", "Central Tax(₹)", "State/UT Tax(₹)", "Cess(₹)", "", "", "", "", ""]),
    "cdnr": (["GSTIN of supplier", "Trade/Legal name", "Credit note/Debit note details", "", "", "", "", "Place of supply",
              "Supply Attract Reverse Charge", "Taxable Value (₹)", "Tax Amount", "", "", "", "GSTR-1/IFF/GSTR-5 Period",
              "GSTR-1/IFF/GSTR-5 Filing Date", "ITC Availability", "Reason", "Applicable % of Tax Rate"],
             ["", "", "Note number", "Note type", "Note Supply type", "Note date", "Note Value (₹)", "", "", "",
              "Integrated Tax(₹)", "Central Tax(₹)", "State/UT Tax(₹)", "Cess(₹)", "", "", "", "", ""]),
}
SHEET_NAMES = {"b2b": "B2B", "b2ba": "B2BA", "cdnr": "B2B-CDNR", "cdnra": "B2B-CDNRA"}


def write_2b_excel(b2b: pd.DataFrame, path) -> Path:
    from openpyxl import Workbook
    wb = Workbook(); ws0 = wb.active; ws0.title = "Read me"
    ws0.append(["Goods and Services Tax - GSTR-2B"]); ws0.append(["Synthetic fixture built from the project's generator; not real data."])
    by_sec = {}
    for rec in _rows_with_amendments(b2b):
        by_sec.setdefault(rec["sec"], []).append(rec)
    for sec in ["b2b", "b2ba", "cdnr", "cdnra"]:
        ws = wb.create_sheet(SHEET_NAMES[sec]); base = "cdnr" if sec.startswith("cdnr") else "b2b"
        groups, labels = (list(x) for x in TWO_B_HEADERS[base])
        if sec.endswith("a"):  # amendment tables carry the original document's number and date first
            o = "Note" if base == "cdnr" else "Invoice"
            groups = [f"{o} details (Original)", ""] + groups; labels = [f"{o} number", f"{o} date"] + labels
        ws.append(["Goods and Services Tax - GSTR-2B"]); ws.append([f"Table {SHEET_NAMES[sec]}"]); ws.append([])
        ws.append(groups); ws.append(labels)
        for rec in by_sec.get(sec, []):
            r = rec["r"]; note = base == "cdnr"
            row = [r.supplier_gstin, "SUPPLIER", r.inv_no]
            row += ["Credit Note" if r.doc_type == "CRN" else "Debit Note", "Regular"] if note else ["Regular"]
            row += [_dmy(r.inv_date), round(abs(r.taxable) + abs(r.igst) + abs(r.cgst) + abs(r.sgst), 2),
                    r.supplier_gstin[:2], "No", round(abs(r.taxable), 2), round(abs(r.igst), 2), round(abs(r.cgst), 2),
                    round(abs(r.sgst), 2), 0, "Apr'26", "11-05-2026", "Yes", "", ""]
            if sec.endswith("a"):
                row = [rec["orig"], _dmy(r.inv_date)] + row
            ws.append(row)
    wb.save(path)
    return Path(path)


def _indian(x: float) -> str:
    """12345678.5 -> '1,23,45,678.50'; negatives in brackets, as accounting exports often show them."""
    neg = x < 0; s = f"{abs(x):.2f}"; whole, frac = s.split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:]); head = head[:-2]
    if head:
        groups.insert(0, head)
    txt = ",".join(groups + [tail]) + "." + frac
    return f"({txt})" if neg else txt


def write_tally_csv(pr: pd.DataFrame, path) -> Path:
    rows = [["Demo Traders Pvt Ltd (synthetic)"], ["Purchase Register"], ["1-Apr-2026 to 30-Apr-2026"], []]
    rows.append(["Date", "Particulars", "Voucher Type", "Voucher No.", "Supplier Invoice No.", "Supplier Invoice Date",
                 "GSTIN/UIN", "Taxable Value", "Input IGST", "Input CGST", "Input SGST", "Gross Total"])
    for k, r in enumerate(pr.itertuples()):
        gross = r.taxable + r.igst + r.cgst + r.sgst
        rows.append([_dmy(pd.Timestamp(r.inv_date) + pd.Timedelta(days=2)), "SUPPLIER", "Purchase", f"PUR/{k + 1:04d}",
                     r.inv_no, _dmy(r.inv_date), r.supplier_gstin, _indian(r.taxable), _indian(r.igst), _indian(r.cgst),
                     _indian(r.sgst), _indian(gross)])
    width = max(len(r) for r in rows)
    pd.DataFrame([r + [""] * (width - len(r)) for r in rows]).to_csv(path, index=False, header=False, encoding="utf-8")
    return Path(path)


def write_busy_xlsx(pr: pd.DataFrame, path) -> Path:
    from openpyxl import Workbook
    wb = Workbook(); ws = wb.active; ws.title = "Purchase Register"
    ws.append(["Demo Traders Pvt Ltd (synthetic)"]); ws.append(["Purchase Register (GST)"])
    ws.append(["Bill No.", "Bill Date", "Party Name", "Party GSTIN", "Document Type", "Taxable Amt", "Tax Rate", "IGST Amt",
               "CGST Amt", "SGST Amt"])
    kind = {"INV": "Invoice", "CRN": "Credit Note", "DBN": "Debit Note"}
    for r in pr.itertuples():
        ws.append([r.inv_no, pd.Timestamp(r.inv_date).to_pydatetime(), "SUPPLIER", r.supplier_gstin, kind[r.doc_type],
                   float(r.taxable), f"{int(r.rate)}%", float(r.igst), float(r.cgst), float(r.sgst)])
    wb.save(path)
    return Path(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="tests/fixtures")
    out = Path(ap.parse_args().out); out.mkdir(parents=True, exist_ok=True)
    c = fixture_case()
    write_2b_json(c.b2b, out / "gstr2b_portal_v3_items.json", "v3")
    write_2b_json(c.b2b, out / "gstr2b_portal_v4_totals.json", "v4")
    write_2b_excel(c.b2b, out / "gstr2b_portal.xlsx")
    write_tally_csv(c.pr, out / "purchase_register_tally.csv")
    write_busy_xlsx(c.pr, out / "purchase_register_busy.xlsx")
    (out / "README.md").write_text(
        "# Synthetic fixtures (no real data)\n\nBuilt by `python scripts/make_fixtures.py` from the generator "
        f"(case {FIXTURE_CASE}). GSTR-2B in the portal's JSON (v3.0 and v4.0 layouts) and Excel layouts, with amendments "
        "and credit/debit notes; purchase registers in a Tally-style CSV and a Busy-style Excel layout. Every GSTIN, "
        "invoice and amount is generated.\n", encoding="utf-8")
    print(f"wrote fixtures to {out}: {len(c.pr)} register rows, {len(c.b2b)} GSTR-2B documents")


if __name__ == "__main__":
    main()
