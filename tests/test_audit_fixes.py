"""Fixes from the sceptical code audit (29 Nov 2026): no silent failure may turn into a clearance.
- amounts written the Indian way are read; an unreadable amount is flagged, never read as 0, and its entry is never
  cleared;
- a damaged anon_meta.json is treated as masked (the safe side), with a warning;
- the e2e study skips a model family only when its library is missing, never on a bug."""
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import gstrecon.reconcile as rc
from gstrecon.generate import make_case
from gstrecon.ingest import amounts, unreadable_amounts

ROOT = Path(__file__).resolve().parents[1]
USER_COLS = ["supplier_gstin", "inv_no", "inv_date", "doc_type", "rate", "taxable", "igst", "cgst", "sgst"]


def test_indian_amount_formats_are_read_and_unreadable_ones_flagged():
    vals = ["1,00,000/-", "Rs 500", "Rs. 500", "INR 500", "₹ 1,234.50", "(1,234.50)", "-500", "Nil", "-", "1\xa0234.00",
            "500.00 Dr", "abc", "", None]
    got = amounts(pd.Series(vals, dtype=object)).tolist()
    assert got[:10] == [100000.0, 500.0, 500.0, 500.0, 1234.5, -1234.5, -500.0, 0.0, 0.0, 1234.0]
    assert all(np.isnan(x) for x in got[10:])
    assert unreadable_amounts(pd.Series(vals, dtype=object)).tolist() == [False] * 10 + [True, True, False, False]


@pytest.fixture()
def stub(tmp_path, monkeypatch):
    from test_core import _stub_model
    path, _ = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    return path


def test_an_entry_with_an_unreadable_amount_is_never_cleared(stub, tmp_path):
    c = make_case("w", 4712, "medium")
    pr = c.pr[USER_COLS].astype(object)
    rep0 = None
    for bad in (False, True):
        d = pr.copy()
        if bad:
            d.loc[0, "taxable"] = f"{float(pr.loc[0, 'taxable']):.2f} Dr"
        d.to_csv(tmp_path / "pr.csv", index=False); c.b2b[USER_COLS].to_csv(tmp_path / "b2b.csv", index=False)
        log = io.StringIO()
        with redirect_stdout(log):
            res = rc.run(str(tmp_path / "pr.csv"), str(tmp_path / "b2b.csv"), str(tmp_path / "r.csv"), alpha=0.05)
        rep = res["report"].set_index("pr_row").sort_index()
        if not bad:
            rep0 = rep
            continue
        assert rep.loc[0, "decision"] == "REFER" and rep.loc[0, "reason"].startswith("Amount could not be read")
        assert rep.loc[0, "why"].startswith("Held for review: an amount in this register entry could not be read")
        assert "1 register entries have an amount that could not be read (register rows 0)" in log.getvalue()
        assert rep0.loc[0, "decision"] == "CLEAR"  # it would have been cleared with a readable amount


def test_a_damaged_meta_file_counts_as_masked(tmp_path, capsys):
    f = tmp_path / "pr.csv"; f.write_text("x\n")
    from gstrecon.anonymise import META_FILE
    for content in ("{not json", "[1, 2]"):
        (tmp_path / META_FILE).write_text(content)
        assert rc.masked_inputs(str(f)) is True
        assert "could not be read; treating the inputs as masked" in capsys.readouterr().out
    (tmp_path / META_FILE).write_text(json.dumps({"invoice_numbers_masked": False}))
    assert rc.masked_inputs(str(f)) is False


def test_e2e_skips_a_family_only_when_its_library_is_missing(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import e2e

    def missing(fam, params, seed):
        raise ImportError("no module named lightgbm")

    def buggy(fam, params, seed):
        raise TypeError("unexpected keyword")
    monkeypatch.setattr(e2e, "make_clf", missing)
    assert e2e.available_families() == []
    monkeypatch.setattr(e2e, "make_clf", buggy)
    with pytest.raises(TypeError):
        e2e.available_families()
