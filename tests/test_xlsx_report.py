"""The accountant's Excel report: sheet structure, plain-English reason codes on known cases, and reviewer decisions
read back as certification labels."""
import numpy as np
import pandas as pd
import pytest

import gstrecon.reconcile as rc
from gstrecon.generate import make_case
from gstrecon.xlsx_report import CORRECT_COL, DECISION_COL, read_review_labels, reason_codes

openpyxl = pytest.importorskip("openpyxl")
USER_COLS = ["supplier_gstin", "inv_no", "inv_date", "doc_type", "rate", "taxable", "igst", "cgst", "sgst"]
G = "27AAPFU0939F1ZV"


@pytest.fixture()
def model(tmp_path, monkeypatch):
    from test_core import _stub_model
    path, _ = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    return path


@pytest.fixture()
def month(tmp_path):
    c = make_case("x", 4711, "medium")
    pr, b2b = tmp_path / "pr.csv", tmp_path / "b2b.csv"
    c.pr[USER_COLS].to_csv(pr, index=False); c.b2b[USER_COLS].to_csv(b2b, index=False)
    return c, str(pr), str(b2b)


def _report(month, tmp_path):
    c, pr, b2b = month
    x = tmp_path / "rep.xlsx"
    rc.run(pr, b2b, str(tmp_path / "rep.csv"), xlsx=str(x))
    return c, x


def test_workbook_structure_and_counts(model, month, tmp_path):
    c, x = _report(month, tmp_path)
    wb = openpyxl.load_workbook(x)
    assert wb.sheetnames == ["Summary", "CLEAR", "REVIEW", "UNMATCHED PR", "UNMATCHED 2B", "BY SUPPLIER"]
    assert not wb.vba_archive  # no macros
    for name in wb.sheetnames[1:]:
        ws = wb[name]
        assert ws.freeze_panes == "B2" and ws.auto_filter.ref and ws.auto_filter.ref.startswith("A1:")
        assert all(ws.column_dimensions[k].width >= 8 for k in ws.column_dimensions)
    assert wb["Summary"].freeze_panes == "A2"
    S = pd.read_excel(x, sheet_name=None)
    csv = pd.read_csv(tmp_path / "rep.csv", encoding="utf-8-sig")
    n = len(c.pr)
    assert len(S["CLEAR"]) == (csv.decision == "CLEAR").sum()
    assert len(S["CLEAR"]) + len(S["REVIEW"]) + len(S["UNMATCHED PR"]) == n
    assert set(S["CLEAR"]["PR row"]) | set(S["REVIEW"]["PR row"]) | set(S["UNMATCHED PR"]["PR row"]) == set(range(n))
    used = set(S["CLEAR"]["GSTR-2B row"]) | set(S["REVIEW"].loc[S["REVIEW"].Status.str.startswith("proposed"), "GSTR-2B row"])
    assert set(S["UNMATCHED 2B"]["GSTR-2B row"]).isdisjoint(used)
    itc = S["REVIEW"]["PR ITC"].abs().to_numpy()
    assert (np.diff(itc) <= 1e-9).all() and list(S["REVIEW"].Priority) == list(range(1, len(itc) + 1))
    for name in ("CLEAR", "REVIEW"):
        assert {DECISION_COL, CORRECT_COL} <= set(S[name].columns) and S[name][DECISION_COL].isna().all()
    summ = dict(zip(S["Summary"].Item, S["Summary"].Value))
    assert int(summ["Cleared automatically"]) == len(S["CLEAR"]) and summ["Purchase register file"] == "pr.csv"
    assert len(str(summ["Model file SHA-256 (first 16)"])) == 16 and "Reasons" in S["REVIEW"]


def _row(inv, taxable=1000.0, rate=18, date="2026-04-10", gstin=G, doc="INV"):
    itc = round(taxable * rate / 100, 2)
    return pd.Series(dict(supplier_gstin=gstin, inv_no=inv, taxable=taxable, itc=itc, rate=rate, inv_date=pd.Timestamp(date), doc_type=doc))


@pytest.mark.parametrize("pr_kw,b_kw,expect", [
    (dict(inv="A1266"), dict(inv="A1264"), "invoice no. differs by 1 digit (A1266 vs A1264)"),
    (dict(inv="A1246"), dict(inv="A1264"), "invoice no. has two characters swapped (A1246 vs A1264)"),
    (dict(inv="A32S5"), dict(inv="A3255"), "invoice no. differs only in look-alike characters"),
    (dict(inv="INV03410"), dict(inv="INV-03410"), "invoice no. formatted differently (INV03410 vs INV-03410)"),
    (dict(inv="A1", taxable=1012.0), dict(inv="A1"), "taxable value differs by ₹12.00 (1.2%)"),
    (dict(inv="A1", rate=18), dict(inv="A1", rate=12), "rate 18% vs 12%"),
    (dict(inv="A1", date="2026-04-19"), dict(inv="A1"), "date 9 days apart"),
    (dict(inv="A1", date="2026-04-05"), dict(inv="A1", date="2026-05-04"), "day and month swapped (05-04-2026 vs 04-05-2026)"),
    (dict(inv="A1", doc="CRN"), dict(inv="A1"), "document type differs (credit note vs invoice)"),
])
def test_reason_codes_on_known_cases(pr_kw, b_kw, expect):
    b = _row(**b_kw); b2b = pd.DataFrame([b])
    codes = reason_codes(_row(**pr_kw), b, b2b, partner=0)
    assert any(expect in x for x in codes), codes


def test_reason_codes_sibling_gstin_typo_threshold_and_not_found():
    b = _row("A1264"); sib = _row("A1265"); b2b = pd.DataFrame([b, sib])
    codes = reason_codes(_row("A1264"), b, b2b, partner=0, confidence=0.9988, threshold=0.9991)
    assert "same-amount sibling exists in GSTR-2B (A1265)" in codes
    assert "confidence 0.99880 below the certified threshold 0.99910" in codes
    typo = G[:5] + ("X" if G[5] != "X" else "Y") + G[6:]
    assert any("typo, corrected by its check digit" in x for x in reason_codes(_row("A1", gstin=typo), _row("A1"), pd.DataFrame([_row("A1")]), 0))
    assert reason_codes(_row("A1"), None, b2b, -1)[0].startswith("not found in GSTR-2B")
    assert reason_codes(_row("A1"), _row("A1"), pd.DataFrame([_row("A1")]), 0) == ["no difference found; below the certified threshold"]


def _fill(x, truth):
    """A reviewer fills every REVIEW row and the first 30 CLEAR rows with the true answer."""
    wb = openpyxl.load_workbook(x); filled = {}
    for name, limit in (("REVIEW", None), ("CLEAR", 30)):
        ws = wb[name]; hdr = [c.value for c in ws[1]]
        ci = {h: k for k, h in enumerate(hdr)}
        for k, row in enumerate(ws.iter_rows(min_row=2)):
            if limit is not None and k >= limit:
                break
            i = int(row[ci["PR row"]].value); t = int(truth[i]); prop = row[ci["GSTR-2B row"]].value
            if prop is not None and int(prop) == t:
                row[ci[DECISION_COL]].value = "Match"
            elif t < 0:
                row[ci[DECISION_COL]].value = "No match"
            else:
                row[ci[CORRECT_COL]].value = t
            filled[i] = t
    wb.save(x)
    return filled


def test_reviewer_decisions_round_trip_into_certify(model, month, tmp_path, capsys):
    c, x = _report(month, tmp_path)
    truth = c.pr.true_2b.to_numpy()
    filled = _fill(x, truth)
    lab = read_review_labels(x)
    assert dict(zip(lab.pr_row, lab.gstr2b_row)) == filled            # every decision read back exactly
    _, pr, b2b = month
    rc.certify(pr, b2b, str(x), 0.05)
    out = capsys.readouterr().out
    assert f"({len(filled)} reviewed rows used)" in out
    M = rc.load_model(rc.MODEL)
    assert M["certified_on"].startswith("user data") and list(M["thresholds"]) == [0.05]
    # the Excel route certifies on the reviewed rows only: recompute that directly and compare the thresholds
    from gstrecon.features import build
    from gstrecon.generate import Case
    from gstrecon.matchers import one_to_one
    P = rc.read_ledger(pr); B = rc.read_ledger(b2b)
    P["true_2b"] = pd.Series(filled).reindex(range(len(P))).fillna(-1).astype(int).values
    P["kind"] = "match"; P["noise"] = ""; P["counterpart"] = -1
    PP, BB, F = build(Case("user", "NA", (0, 0), P, B))
    M0 = rc.load_model(rc.MODEL)
    a, raw = one_to_one(F, M0["scorer"].predict(F), len(PP), len(BB))
    rows = np.array(sorted(filled))
    lam = M0["layer"].certify(PP.assign(case="user").iloc[rows].reset_index(drop=True), a[rows], raw[rows], 0.05)
    assert lam == pytest.approx(M["layer"].lam) or (np.isinf(lam) and np.isinf(M["layer"].lam))


def test_bad_reviewer_input_is_reported(model, month, tmp_path):
    c, x = _report(month, tmp_path)
    with pytest.raises(SystemExit, match="no reviewer decisions"):
        read_review_labels(x)
    wb = openpyxl.load_workbook(x); ws = wb["REVIEW"]; hdr = [h.value for h in ws[1]]
    ws.cell(row=2, column=hdr.index(DECISION_COL) + 1).value = "maybe"
    wb.save(x)
    with pytest.raises(SystemExit, match="unknown reviewer decision"):
        read_review_labels(x)


def test_fixture_reports_generate(model, tmp_path):
    """The Excel report on the real-file fixtures (Tally register + portal GSTR-2B JSON)."""
    from pathlib import Path
    fx = Path(__file__).resolve().parent / "fixtures"
    rc.run(str(fx / "purchase_register_tally.csv"), str(fx / "gstr2b_portal_v4_totals.json"), str(tmp_path / "r.csv"),
           xlsx=str(tmp_path / "r.xlsx"))
    S = pd.read_excel(tmp_path / "r.xlsx", sheet_name=None)
    assert len(S["CLEAR"]) > 0 and S["REVIEW"]["Reasons"].str.len().gt(0).all()
