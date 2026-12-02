"""Real-file formats: GSTR-2B as downloaded from the portal (JSON v3.0/v4.0 layouts, Excel) and purchase registers
as exported from accounting software (Tally-style CSV, Busy-style Excel, custom headers with a mapping). All fixtures
are synthetic (scripts/make_fixtures.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_fixtures as MF  # noqa: E402
from gstrecon import ingest  # noqa: E402
from gstrecon.reconcile import read_ledger  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
COLS = ["supplier_gstin", "inv_no", "inv_date", "taxable", "igst", "cgst", "sgst", "rate", "doc_type"]


@pytest.fixture(scope="module")
def case():
    return MF.fixture_case()


def _canon(df):
    d = df[COLS].copy()
    for c in ("supplier_gstin", "inv_no", "doc_type"):
        d[c] = d[c].astype(str).astype(object)
    d["inv_date"] = pd.to_datetime(d["inv_date"]).dt.date
    for c in ("taxable", "igst", "cgst", "sgst"):
        d[c] = d[c].astype(float).round(2)
    d["rate"] = d["rate"].astype(int)
    return d.sort_values(["supplier_gstin", "inv_no", "taxable"]).reset_index(drop=True)


@pytest.mark.parametrize("writer", ["json_v3", "json_v4", "excel"])
def test_gstr2b_round_trip_with_notes_and_amendments(case, writer, tmp_path):
    path = {"json_v3": lambda: MF.write_2b_json(case.b2b, tmp_path / "2b.json", "v3"),
            "json_v4": lambda: MF.write_2b_json(case.b2b, tmp_path / "2b.json", "v4"),
            "excel": lambda: MF.write_2b_excel(case.b2b, tmp_path / "2b.xlsx")}[writer]()
    got = read_ledger(str(path))
    exp = MF.expected_after_amendments(case.b2b)
    pd.testing.assert_frame_equal(_canon(got), _canon(exp))
    # credit notes negative, debit notes positive, amended documents replace their originals
    assert (got.loc[got.doc_type == "CRN", "taxable"] < 0).all() and (got.loc[got.doc_type == "DBN", "taxable"] > 0).all()
    plan = MF.amendments(case.b2b); same = case.b2b.loc[plan["same"]]
    hits = got[(got.supplier_gstin == same.supplier_gstin) & (got.inv_no == same.inv_no)]
    assert len(hits) == 1 and hits.iloc[0]["section"] == "b2ba" and hits.iloc[0]["taxable"] == pytest.approx(same.taxable + 100)
    assert "OLD/0001-A" in set(got.inv_no) and "OLD/0001" not in set(got.inv_no)
    assert set(got.section) == {"b2b", "b2ba", "cdnr", "cdnra"}


def test_tally_csv_uses_supplier_invoice_number_and_date_not_the_voucher(case):
    got = read_ledger(str(FIX / "purchase_register_tally.csv"))
    # no document-type column: credit notes are recognised by their negative amounts, but a debit note looks like an
    # invoice (known limit, README); everything else must round-trip exactly
    exp = case.pr.assign(doc_type=case.pr.doc_type.replace({"DBN": "INV"}))
    pd.testing.assert_frame_equal(_canon(got), _canon(exp))  # Indian digit grouping, brackets, dd-mm-yyyy
    assert not got.inv_no.str.startswith("PUR/").any()        # voucher numbers ignored


def test_busy_excel_with_title_rows_percent_rates_and_document_types(case):
    got = read_ledger(str(FIX / "purchase_register_busy.xlsx"))
    pd.testing.assert_frame_equal(_canon(got), _canon(case.pr))  # 'Debit Note' / 'Credit Note' in a type column


def test_committed_fixtures_match_the_generator(case, tmp_path):
    """The text fixtures in tests/fixtures are exactly what scripts/make_fixtures.py writes (Excel files carry a
    timestamp, so they are compared through their content above)."""
    MF.write_2b_json(case.b2b, tmp_path / "v3.json", "v3"); MF.write_tally_csv(case.pr, tmp_path / "t.csv")
    assert (tmp_path / "v3.json").read_bytes() == (FIX / "gstr2b_portal_v3_items.json").read_bytes()
    assert (tmp_path / "t.csv").read_text(encoding="utf-8") == (FIX / "purchase_register_tally.csv").read_text(encoding="utf-8")


def test_custom_headers_need_a_mapping(tmp_path):
    f = tmp_path / "reg.csv"
    f.write_text("Vendor Tax ID,Ref,Posted On,Net Amount,Tax\n27AAPFU0939F1ZV,A-7,05-04-2026,\"1,000.00\",180\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="missing required columns"):
        read_ledger(str(f))
    m = tmp_path / "map.json"
    m.write_text(json.dumps({"supplier_gstin": "Vendor Tax ID", "inv_no": "Ref", "inv_date": "Posted On",
                             "taxable": "Net Amount", "tax_amount": "Tax"}), encoding="utf-8")
    d = read_ledger(str(f), str(m))
    assert d.inv_no[0] == "A-7" and str(d.inv_date[0]) == "2026-04-05" and d.taxable[0] == 1000 and d.itc[0] == 180 and d.rate[0] == 18
    with pytest.raises(SystemExit, match="not found"):
        read_ledger(str(f), {"inv_no": "Reference"})
    m.write_text(json.dumps({"invoice": "Ref"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="unknown target"):
        read_ledger(str(f), str(m))


@pytest.mark.parametrize("raw,val", [("1,23,456.78", 123456.78), ("₹ 1,000", 1000.0), ("(500.00)", -500.0), ("-12", -12.0),
                                     ("Rs.5", 5.0), (7, 7.0), ("", np.nan), (None, np.nan), ("abc", np.nan)])
def test_parse_amount(raw, val):
    got = ingest.parse_amount(raw)
    assert (np.isnan(got) and np.isnan(val)) or got == val


@pytest.mark.parametrize("raw,code", [("Credit Note", "CRN"), ("C", "CRN"), ("Debit note", "DBN"), ("D", "DBN"),
                                      ("R", "INV"), ("Tax Invoice", "INV"), ("INV", "INV"), ("CRN", "CRN"), ("misc", "")])
def test_doc_type_codes(raw, code):
    assert ingest.doc_type_code(raw) == code


def test_register_without_a_header_row_is_reported(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("just,some,numbers\n1,2,3\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="header row"):
        read_ledger(str(f))


def test_excel_without_2b_tables_is_treated_as_a_register(case, tmp_path):
    assert not ingest.is_gstr2b_excel(FIX / "purchase_register_busy.xlsx")
    from openpyxl import Workbook
    wb = Workbook(); wb.active.title = "B2B"; wb.active.append(["no header here"]); wb.save(tmp_path / "e.xlsx")
    with pytest.raises(SystemExit, match="no GSTR-2B table"):
        ingest.read_gstr2b_excel(tmp_path / "e.xlsx")


def test_reconcile_runs_end_to_end_on_portal_and_tally_files(case, tmp_path, monkeypatch):
    """The tool on the real-file layouts: cleared rows point at the right GSTR-2B document."""
    import gstrecon.reconcile as rc
    from test_core import _stub_model
    path, _ = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    out = tmp_path / "rep.csv"
    rc.run(str(FIX / "purchase_register_tally.csv"), str(FIX / "gstr2b_portal_v4_totals.json"), str(out))
    rep = pd.read_csv(out, encoding="utf-8-sig", dtype={"inv_no": str, "gstr2b_inv_no": str})
    cl = rep[rep.decision == "CLEAR"]
    assert len(rep) == len(case.pr) and len(cl) > 0.5 * len(rep)
    truth = case.pr.true_2b.to_numpy()[cl.pr_row.to_numpy()]
    want = np.array([case.b2b.inv_no.iloc[t] if t >= 0 else "" for t in truth])
    assert (cl.gstr2b_inv_no.to_numpy() == want).mean() > 0.95


def test_anonymiser_accepts_portal_and_accounting_files(case, tmp_path):
    """The anonymiser takes the same files as the tool (portal JSON, Tally CSV with title rows) and its output still
    reads and reconciles: GSTINs replaced consistently across both files, no supplier names anywhere."""
    from gstrecon.anonymise import anonymise_files
    from gstrecon.gstin import is_valid
    out = anonymise_files(str(FIX / "purchase_register_tally.csv"), str(FIX / "gstr2b_portal_v3_items.json"),
                          str(tmp_path / "anon"), key="k")
    P, B = read_ledger(out["pr"]), read_ledger(out["b2b"])
    assert Path(out["b2b"]).name == "anon_b2b.csv" and len(P) == len(case.pr)
    real = set(case.pr.supplier_gstin) | set(case.b2b.supplier_gstin)
    assert not (set(P.supplier_gstin) | set(B.supplier_gstin)) & real
    assert all(is_valid(g) for g in B.supplier_gstin)
    text = Path(out["pr"]).read_text(encoding="utf-8") + Path(out["b2b"]).read_text(encoding="utf-8")
    assert "SUPPLIER" not in text and "Demo Traders" not in text
    # the pairing structure survives: same invoice numbers, and a GSTIN shared by both files maps to the same value
    assert list(P.inv_no) == list(case.pr.inv_no)
