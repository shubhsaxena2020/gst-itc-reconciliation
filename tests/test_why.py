"""Plain-language explanations (gstrecon.why) and their use in the report: every row gets a 'why' that matches its
decision, in English and Hindi, and the by-supplier summary adds up. Uses the tiny stub model (tests/test_core)."""
import re
import string
from types import SimpleNamespace as R

import numpy as np
import pandas as pd
import pytest

import gstrecon.reconcile as rc
from gstrecon import why
from gstrecon.generate import make_case
from gstrecon.gstin import correct_single_error

USER_COLS = ["supplier_gstin", "inv_no", "inv_date", "doc_type", "rate", "taxable", "igst", "cgst", "sgst"]


def _row(**k):
    base = dict(supplier_gstin="27AAPFU0939F1ZV", inv_no="INV/2025-26/0042", inv_date=pd.Timestamp("2025-11-05"),
                doc_type="INV", rate=18, taxable=1000.0, itc=180.0)
    base.update(k)
    return R(**base)


def _codes(items):
    out = [c for c, _ in items]
    for c, v in items:
        if c == "differs":
            out += [x for x, _ in v["items"]]
    return out


def test_indian_rupee_grouping():
    assert why.inr(1234567.5) == "12,34,567.50" and why.inr(999) == "999.00" and why.inr(-100000) == "-1,00,000.00"


def test_every_phrase_exists_in_both_languages_with_the_same_placeholders():
    f = lambda t: sorted(x[1] for x in string.Formatter().parse(t) if x[1])  # noqa: E731
    for code, (en, hi) in why.PHRASES.items():
        assert f(en) == f(hi), code
        assert re.search(r"[ऀ-ॿ]", hi), code  # Devanagari
    assert all(len(v) == 2 for v in list(why.FIELDS.values()) + list(why.DOCS.values()))


def test_exact_match_lists_what_agrees():
    items = why.explain_row(_row(), _row(), "cleared", conf=0.99999, level=0.98)
    assert items[0][0] == "cleared" and set(items[1][1]["fields"]) == {"gstin", "inv", "amount", "rate", "date", "doc"}
    en, hi = why.render(items, "en"), why.render(items, "hi")
    assert en.startswith("Cleared: confidence 99.999% is at or above the certified cut-off 98.000%.")
    assert hi.startswith("स्वीकृत:") and "{" not in en + hi


def test_each_kind_of_difference_is_named():
    g = "27AAPFU0939F1ZV"; typo = g[:5] + ("B" if g[5] != "B" else "C") + g[6:]
    assert g in correct_single_error(typo)
    b = _row()
    b1042 = _row(inv_no="INV/2025-26/1042")
    cases = {
        "gstin_typo": _row(supplier_gstin=typo), "inv_format": _row(inv_no="inv-2025-26-42"),
        "inv_swap": _row(inv_no="INV/2025-26/0024"), "inv_lookalike": _row(inv_no="INV/2025-26/1O42"),
        "inv_onechar": _row(inv_no="INV/2025-26/0043"), "amt_round": _row(taxable=1000.5),
        "amt_differs": _row(taxable=1200.0), "rate_differs": _row(rate=5), "date_apart": _row(inv_date=pd.Timestamp("2025-11-08")),
        "date_swap": _row(inv_date=pd.Timestamp("2025-05-11")), "date_missing": _row(inv_date=pd.NaT),
        "doc_differs": _row(doc_type="CRN"), "tax_differs": _row(itc=170.0),
    }
    for code, r in cases.items():
        items = why.explain_row(r, b1042 if code == "inv_lookalike" else b, "held_low", conf=0.9, level=0.98)
        assert code in _codes(items), (code, items)
        for lang in why.LANGS:
            assert "{" not in why.render(items, lang)
    s = why.explain_row(_row(), b, "held_low", conf=0.9, level=0.98, siblings=["A1", "A2", "A3", "A4"])
    assert "siblings" in _codes(s) and "4 other GSTR-2B line(s)" in why.render(s) and "A1, A2, A3 ..." in why.render(s)
    assert why.render(why.explain_row(_row(), None, "not_in_2b")).startswith("Not in GSTR-2B")


@pytest.fixture()
def stub(tmp_path, monkeypatch):
    from test_core import _stub_model
    path, _ = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    return path


def test_report_has_a_why_for_every_row_matching_its_decision(stub, tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    c = make_case("w", 4712, "medium")
    c.pr[USER_COLS].to_csv(tmp_path / "pr.csv", index=False); c.b2b[USER_COLS].to_csv(tmp_path / "b2b.csv", index=False)
    res = rc.run(str(tmp_path / "pr.csv"), str(tmp_path / "b2b.csv"), str(tmp_path / "r.csv"), alpha=0.05,
                 xlsx=str(tmp_path / "r.xlsx"))
    rep = pd.read_csv(tmp_path / "r.csv", encoding="utf-8-sig")
    assert "why" in rep.columns and rep.why.notna().all() and len(rep) == len(c.pr)
    assert (rep.why.str.startswith("Cleared:") == (rep.decision == "CLEAR")).all()
    assert rep.loc[rep.reason.str.startswith("Not found"), "why"].str.startswith("Not in GSTR-2B").all()
    assert list(rep.decision) == list(res["report"].decision)  # the returned report is the written one
    sup = res["suppliers"]
    assert sup.entries.sum() == len(rep) and sup.cleared.sum() == (rep.decision == "CLEAR").sum()
    assert np.isclose(sup.itc_total.sum(), rep.itc.abs().sum()) and np.isclose(
        sup.itc_cleared.sum(), rep.loc[rep.decision == "CLEAR", "itc"].abs().sum())
    assert (sup.itc_at_stake.diff().dropna() <= 1e-9).all()  # largest money at stake first
    wb = openpyxl.load_workbook(tmp_path / "r.xlsx")
    ws = wb["BY SUPPLIER"]
    assert [x.value for x in ws[1]][:2] == ["Supplier GSTIN", "Entries"] and ws.max_row - 1 == len(sup)
