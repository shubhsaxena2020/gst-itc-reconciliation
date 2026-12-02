"""Synthetic stand-in for a firm's real export, to test the validation pipeline before any real data exist.

Six months of one synthetic buyer (2026-04 .. 2026-09), from never-used generator seeds 12_000_000 .. 12_000_005
(registered in scripts/seed_registry.py as 'validation-fixtures'; no study month is touched). Each month is written the
way a firm would hand it over, messy on purpose:

- purchase register alternately as a Tally-style CSV and a Busy-style Excel sheet: company title rows, headers in odd
  case and spacing, party names in 'Particulars' / 'Party Name', a narration naming the party, a PAN column, a phone
  column, a blank row in the middle, sub-total and grand-total rows, a few entries with no invoice date, no GSTIN (an
  unregistered-looking line) or no tax split, and the generator's own duplicate bookings;
- GSTR-2B as the portal JSON (v3.0 per-line items or v4.0 totals) or the portal Excel, with trade names filled in and
  amendments (B2BA / CDNRA);
- the firm's own reconciliation outcome either as status columns inside the register ('Recon Status', 'Matched 2B
  Invoice No.', in one month also 'GSTIN as per 2B') or, in the last month, as a separate label file (pr_row,
  gstr2b_row) in the tool's `certify` format.

Ground truth for the tests goes to <out>/_truth/<month>.csv (pr_row, gstr2b_row in the frame the tools read: rows of
read_ledger after non-entry rows are dropped; GSTR-2B rows of read_ledger). It is not part of the export.

Usage: python scripts/make_validation_fixtures.py [--out tests/fixtures/validation]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from gstrecon.generate import make_case  # noqa: E402
from make_fixtures import _dmy, _indian, write_2b_excel, write_2b_json  # noqa: E402

SEED0, N_MONTHS, NOISE = 12_000_000, 6, "medium"
MONTHS = [f"2026-{m:02d}" for m in range(4, 4 + N_MONTHS)]
# month -> (register layout, GSTR-2B layout, how the firm's outcome is given)
LAYOUT = {"2026-04": ("tally", "json_v3", "columns"), "2026-05": ("busy", "excel", "columns"),
          "2026-06": ("tally", "json_v4", "columns_gstin"), "2026-07": ("busy", "json_v3", "columns"),
          "2026-08": ("tally", "excel", "columns"), "2026-09": ("busy", "json_v4", "labels")}
STATUS = {"match": "Matched", "duplicate": "Duplicate", "value_mismatch": "Mismatch", "split": "Partially Matched",
          "consolidated": "Mismatch", "missing": "Not in 2B", "timing": "Not in 2B", "wrong_gstin_party": "Not in 2B"}
_SURN = ["Sharma", "Gupta", "Agarwal", "Verma", "Mehta", "Bansal", "Kapoor", "Jain", "Saxena", "Mishra", "Tiwari", "Reddy"]
_TRADE = ["Steel", "Textiles", "Polymers", "Chemicals", "Hardware", "Paper", "Electricals", "Plastics", "Fabrics"]
_FORM = ["Traders", "Enterprises", "Pvt Ltd", "& Sons", "Industries", "Agencies"]


def party_names(gstins, rng: random.Random) -> dict[str, str]:
    """One synthetic trade name per supplier PAN (all registrations of a PAN share it)."""
    out = {}
    for g in sorted(set(gstins)):
        pan = g[2:12]
        out.setdefault(pan, f"{rng.choice(_SURN)} {rng.choice(_TRADE)} {rng.choice(_FORM)}")
    return {g: out[g[2:12]] for g in gstins}


def _phone(rng):
    return "9" + "".join(rng.choice("0123456789") for _ in range(9))


def _messy_pr(pr: pd.DataFrame, b2b: pd.DataFrame, names, rng, outcome: str):
    """Register rows with the oddities a real export has. Returns (records, entry flags): one flag per written data row,
    True for a purchase entry (in pr order), False for blank / total rows."""
    recs, is_entry = [], []
    blank_at, no_date, no_gstin, no_split = len(pr) // 2, {3, 17}, {11}, {5, 23}
    for k, r in enumerate(pr.itertuples()):
        if k == blank_at:
            recs.append(None); is_entry.append(False)
        g = r.supplier_gstin
        rec = dict(k=k, date=_dmy(pd.Timestamp(r.inv_date) + pd.Timedelta(days=2)), party=names.get(g, "Cash Purchase"),
                   gstin="" if k in no_gstin else g, inv=r.inv_no, inv_date="" if k in no_date else _dmy(r.inv_date),
                   doc={"INV": "Invoice", "CRN": "Credit Note", "DBN": "Debit Note"}[r.doc_type], rate=int(r.rate),
                   taxable=float(r.taxable), igst=float(r.igst), cgst=float(r.cgst), sgst=float(r.sgst), split=k not in no_split,
                   pan=g[2:12], phone=_phone(rng), narration=f"Being goods purchased from {names.get(g, 'party')} vide bill {r.inv_no}")
        rec["status"] = STATUS[r.kind]
        j = int(r.true_2b)
        rec["m_inv"] = b2b.inv_no.iloc[j] if (j >= 0 and r.kind == "match") else ""
        rec["m_gstin"] = b2b.supplier_gstin.iloc[j] if (j >= 0 and r.kind == "match") else ""
        recs.append(rec); is_entry.append(True)
    return recs, is_entry


def write_tally(recs, path, outcome: str, company: str):
    rows = [[company], ["Purchase Register"], ["1-Apr-2026 to 30-Sep-2026"], []]
    head = ["Date", "Particulars", "Voucher Type", "Voucher No.", " Supplier Invoice No. ", "Supplier Invoice Date",
            "  GSTIN/UIN ", "Party PAN", "TAXABLE VALUE", "Input IGST", "Input CGST", "Input SGST", "Gross Total", "Narration"]
    if outcome.startswith("columns"):
        head += ["Recon Status", "Matched 2B Invoice No."] + (["GSTIN as per 2B"] if outcome == "columns_gstin" else [])
    rows.append(head)
    tot = 0.0
    for rec in recs:
        if rec is None:
            rows.append([""] * len(head)); continue
        gross = rec["taxable"] + rec["igst"] + rec["cgst"] + rec["sgst"]; tot += gross
        tax = [_indian(rec["igst"]), _indian(rec["cgst"]), _indian(rec["sgst"])] if rec["split"] else ["", "", ""]
        row = [rec["date"], rec["party"], "Purchase", f"PUR/{rec['k'] + 1:04d}", rec["inv"], rec["inv_date"], rec["gstin"],
               rec["pan"], _indian(rec["taxable"])] + tax + [_indian(gross), rec["narration"]]
        if outcome.startswith("columns"):
            row += [rec["status"], rec["m_inv"]] + ([rec["m_gstin"]] if outcome == "columns_gstin" else [])
        rows.append(row)
    rows.append([""] * 12 + [_indian(tot)] + [""] * (len(head) - 13))         # column total under Gross Total
    rows.append(["", "Grand Total", "", "", "", "", "", "", "", "", "", "", _indian(tot)] + [""] * (len(head) - 13))
    pd.DataFrame(rows).fillna("").to_csv(path, index=False, header=False, encoding="utf-8")


def write_busy(recs, path, outcome: str, company: str):
    from openpyxl import Workbook
    wb = Workbook(); ws = wb.active; ws.title = "Purchase Register"
    ws.append([company]); ws.append(["Purchase Register (GST)"]); ws.append(["From 01-04-2026 To 30-09-2026"])
    head = ["Bill No.", "Bill Date", "Party Name", "Contact No.", "PARTY GSTIN", "Document Type", "Taxable Amt", "Tax Rate",
            "IGST Amt", "CGST Amt", "SGST Amt", "Remarks"]
    if outcome.startswith("columns"):
        head += ["Recon Status", "Matched 2B Invoice No."] + (["GSTIN as per 2B"] if outcome == "columns_gstin" else [])
    ws.append(head)
    for rec in recs:
        if rec is None:
            ws.append([]); continue
        d = pd.to_datetime(rec["inv_date"], dayfirst=True).to_pydatetime() if rec["inv_date"] else None
        tax = [rec["igst"], rec["cgst"], rec["sgst"]] if rec["split"] else [None, None, None]
        row = [rec["inv"], d, rec["party"], rec["phone"], rec["gstin"] or None, rec["doc"], rec["taxable"],
               f"{rec['rate']}%"] + tax + [rec["narration"]]
        if outcome.startswith("columns"):
            row += [rec["status"], rec["m_inv"] or None] + ([rec["m_gstin"] or None] if outcome == "columns_gstin" else [])
        ws.append(row)
    ws.append(["Sub Total", None, None, None, None, None, float(sum(r["taxable"] for r in recs if r))])
    wb.save(path)


def name_2b(path: Path, names):
    """Fill the trade names the portal file carries (the generic writers put 'SUPPLIER')."""
    if path.suffix == ".json":
        p = json.loads(path.read_text(encoding="utf-8"))
        for sups in p["data"]["docdata"].values():
            for s in sups:
                s["trdnm"] = names.get(s["ctin"], "UNKNOWN SUPPLIER").upper()
        path.write_text(json.dumps(p, indent=1), encoding="utf-8")
    else:
        from openpyxl import load_workbook
        wb = load_workbook(path)
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                cells = [c.value for c in row]
                if "SUPPLIER" in cells:
                    g = next((v for v in cells if isinstance(v, str) and len(v) == 15 and v[:2].isdigit()), None)
                    for c in row:
                        if c.value == "SUPPLIER":
                            c.value = names.get(g, "UNKNOWN SUPPLIER")
        wb.save(path)


def truth(pr, b2b_gen, pr_path, b2b_path) -> pd.DataFrame:
    """Generator truth in the frame the tools read (see module docstring)."""
    from gstrecon.reconcile import read_ledger
    rb = read_ledger(str(b2b_path))
    key = {(g, n): j for j, (g, n) in enumerate(zip(rb.supplier_gstin.astype(str), rb.inv_no.astype(str)))}
    lab = []
    for r in pr.itertuples():
        j = int(r.true_2b)
        lab.append(key.get((b2b_gen.supplier_gstin.iloc[j], b2b_gen.inv_no.iloc[j]), -1) if j >= 0 else -1)
    return pd.DataFrame(dict(pr_row=np.arange(len(pr)), gstr2b_row=lab, kind=pr["kind"].to_numpy()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="tests/fixtures/validation")
    out = Path(ap.parse_args().out)
    (out / "_truth").mkdir(parents=True, exist_ok=True)
    company = "Shree Ganesh Polymers Pvt Ltd (synthetic)"
    for k, month in enumerate(MONTHS):
        c = make_case(f"val{k}", SEED0 + k, NOISE, year=2026, month=4 + k)
        rng = random.Random(SEED0 + k)
        names = party_names(list(c.pr.supplier_gstin) + list(c.b2b.supplier_gstin), rng)
        reg, twob, outcome = LAYOUT[month]
        d = out / month; d.mkdir(exist_ok=True)
        recs, is_entry = _messy_pr(c.pr, c.b2b, names, rng, outcome)
        pr_path = d / ("purchase_register.csv" if reg == "tally" else "purchase_register.xlsx")
        (write_tally if reg == "tally" else write_busy)(recs, pr_path, outcome, company)
        if twob == "excel":
            b2b_path = write_2b_excel(c.b2b, d / "gstr2b.xlsx")
        else:
            b2b_path = write_2b_json(c.b2b, d / "gstr2b.json", twob[-2:])
        name_2b(b2b_path, names)
        t = truth(c.pr, c.b2b, pr_path, b2b_path)
        t.to_csv(out / "_truth" / f"{month}.csv", index=False)
        if outcome == "labels":  # the firm's outcome as a separate file, rows as the tool reads the register
            eff = t.copy()
            eff.loc[eff.kind != "match", "gstr2b_row"] = -1     # the firm marks the second copy of a duplicate as invalid
            eff[["pr_row", "gstr2b_row"]].to_csv(d / "reconciliation_outcome.csv", index=False)
        print(f"{month}: {len(c.pr)} entries ({reg}), {len(c.b2b)} GSTR-2B documents ({twob}), outcome as {outcome}")
    (out / "README.md").write_text(
        "# Synthetic 'real export' fixtures for the validation pipeline (no real data)\n\n"
        f"Built by `python scripts/make_validation_fixtures.py` from generator seeds {SEED0}..{SEED0 + N_MONTHS - 1} "
        f"(noise '{NOISE}'), registered as 'validation-fixtures'. Company, party names, PANs, phone numbers and GSTINs are "
        "all generated. `_truth/` holds the generator's answer key for the tests and is not part of an export.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
