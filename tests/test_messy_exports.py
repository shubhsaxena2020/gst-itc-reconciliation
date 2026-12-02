"""The shipped tool and the web demo on files shaped like a firm's real export (tests/fixtures/validation): title rows,
odd headers, party names and narrations, blank and total rows, missing dates / GSTIN / tax split, duplicate bookings,
credit notes, GSTIN typos, mixed date formats, a Windows console that cannot print the rupee sign. The stub model
(tests/test_core) runs everywhere; the checks against the generator truth need the shipped model (.venv-model)."""
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

openpyxl = pytest.importorskip("openpyxl")
import gstrecon.reconcile as rc  # noqa: E402
from gstrecon.reconcile import _parse_dates, entry_rows, read_ledger  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures" / "validation"
MONTHS = sorted(d.name for d in FX.iterdir() if re.fullmatch(r"\d{4}-\d{2}", d.name))
SHIPPED = ROOT / "models" / "recon_model.joblib"


def _files(month):
    d = FX / month
    return next(d.glob("purchase_register.*")), next(d.glob("gstr2b.*"))


def _shipped_loads():
    try:
        rc.load_model(SHIPPED)
        return True
    except Exception:
        return False


needs_shipped = pytest.mark.skipif(not _shipped_loads(), reason="shipped model loads only in .venv-model")


@pytest.fixture()
def stub(tmp_path, monkeypatch):
    from test_core import _stub_model
    path, _ = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    return path


# ------------------------------------------------------------------ reading
def test_dates_in_mixed_formats_are_each_read_by_their_own_shape():
    got = _parse_dates(pd.Series(["05-04-2026", "2026-04-07", "07/04/2026", "7-Apr-2026", "07.04.2026",
                                  "2026-04-09 00:00:00", "", None, "13/04/2026", "5-4-26", "31-02-2026"])).tolist()
    d = pd.Timestamp
    assert [x if pd.isna(x) else d(x) for x in got][:6] == [d("2026-04-05"), d("2026-04-07"), d("2026-04-07"),
                                                         d("2026-04-07"), d("2026-04-07"), d("2026-04-09")]
    assert pd.isna(got[6]) and pd.isna(got[7]) and d(got[8]) == d("2026-04-13") and d(got[9]) == d("2026-04-05")
    assert pd.isna(got[10])  # 31 February: unreadable, not silently moved


@pytest.mark.parametrize("month", MONTHS)
def test_messy_registers_read_into_the_tools_columns(month):
    pr_path, b2b_path = _files(month)
    pr, b2b = read_ledger(str(pr_path)), read_ledger(str(b2b_path))
    truth = pd.read_csv(FX / "_truth" / f"{month}.csv")
    keep = entry_rows(pr)
    assert keep.sum() == len(truth) and keep[: len(truth)].all()   # only the total rows at the end drop out
    e = pr[keep].reset_index(drop=True)
    assert e.taxable.notna().all() and (e.doc_type.isin(["INV", "CRN", "DBN"])).all()
    assert ((e.doc_type == "CRN") == (e.taxable < 0)).all()           # credit notes negative, brackets or doc type
    assert e.inv_date.isna().sum() == 2                               # the two entries written without a date
    assert e.supplier_gstin.map(lambda v: v is None or str(v).strip() == "").sum() == 1
    assert len(b2b) > 0 and b2b.inv_date.notna().all()


# ------------------------------------------------------------------ the tool (stub model)
def test_run_skips_total_rows_keeps_register_row_numbers_and_never_clears_a_row_without_gstin(stub, tmp_path):
    pr_path, b2b_path = _files("2026-04")
    raw = pd.read_csv(pr_path, header=None, dtype=str, keep_default_na=False)
    sub = [""] * raw.shape[1]; sub[1] = "Sub Total"; sub[12] = "1,00,000.00"
    mid = 4 + 1 + 100                                                  # after the 100th entry (title rows + header first)
    raw = pd.concat([raw.iloc[:mid], pd.DataFrame([sub]), raw.iloc[mid:]], ignore_index=True)
    p = tmp_path / "Purchase Register.csv"; raw.to_csv(p, header=False, index=False)
    out = tmp_path / "report.csv"
    rc.run(str(p), str(b2b_path), str(out), xlsx=str(tmp_path / "report.xlsx"))
    rep = pd.read_csv(out, encoding="utf-8-sig")
    all_rows = read_ledger(str(p))
    keep = entry_rows(all_rows)
    assert sorted(rep.pr_row) == list(np.flatnonzero(keep))            # register row numbers, the sub-total skipped
    assert 100 not in set(rep.pr_row) and len(rep) == keep.sum()
    assert (rep.set_index("pr_row").loc[np.flatnonzero(keep), "inv_no"].astype(str).values
            == all_rows.loc[keep, "inv_no"].astype(str).values).all()
    no_g = rep[rep.supplier_gstin.isna()]
    assert len(no_g) == 1 and (no_g.decision == "REFER").all() and no_g.reason.str.contains("GSTIN missing").all()
    nodate = all_rows.index[keep & all_rows.inv_date.isna().to_numpy()]
    assert rep.set_index("pr_row").loc[nodate, "reason"].str.contains("date missing").all()
    wb = pd.read_excel(tmp_path / "report.xlsx", sheet_name=None)
    shown = pd.concat([wb[s]["PR row"] for s in ("CLEAR", "REVIEW", "UNMATCHED PR") if len(wb[s])])
    assert sorted(shown) == sorted(rep.pr_row)                         # the workbook uses the same row numbers


def test_certify_reads_labels_by_register_row_number(stub, tmp_path, capsys):
    pr_path, b2b_path = _files("2026-05")
    truth = pd.read_csv(FX / "_truth" / "2026-05.csv")
    lab = tmp_path / "labels.csv"
    truth[["pr_row", "gstr2b_row"]].to_csv(lab, index=False)
    rc.certify(str(pr_path), str(b2b_path), str(lab), 0.05)
    assert "re-certified" in capsys.readouterr().out


def test_busy_excel_and_portal_excel_run_end_to_end(stub, tmp_path):
    pr_path, b2b_path = _files("2026-05")
    rc.run(str(pr_path), str(b2b_path), str(tmp_path / "r.csv"), xlsx=str(tmp_path / "r.xlsx"))
    rep = pd.read_csv(tmp_path / "r.csv", encoding="utf-8-sig")
    assert len(rep) == len(pd.read_csv(FX / "_truth" / "2026-05.csv"))
    assert not rep.inv_no.astype(str).str.contains("Total").any()


def test_command_line_survives_a_console_that_cannot_print_the_rupee_sign(stub, tmp_path):
    pr_path, b2b_path = _files("2026-04")
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-m", "gstrecon.reconcile", "run", "--pr", str(pr_path), "--b2b", str(b2b_path),
                        "--out", str(tmp_path / "r.csv"), "--xlsx", str(tmp_path / "r.xlsx")],
                       cwd=stub.parent.parent, env=env, capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-800:]
    assert (tmp_path / "r.xlsx").exists() and b"ITC cleared" in r.stdout


# ------------------------------------------------------------------ the web demo (stub model)
@pytest.fixture()
def client(stub, tmp_path, monkeypatch):
    pytest.importorskip("flask")
    import tempfile
    work = tmp_path / "tmp"; work.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(work))
    from gstrecon.web import create_app
    app = create_app(stub); app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize("month", ["2026-04", "2026-05"])
def test_web_demo_accepts_a_messy_export(client, month):
    pr_path, b2b_path = _files(month)
    data = {"alpha": "0.05", "pr": (io.BytesIO(pr_path.read_bytes()), pr_path.name),
            "b2b": (io.BytesIO(b2b_path.read_bytes()), b2b_path.name)}
    r = client.post("/run", data=data, content_type="multipart/form-data")
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "Traceback" not in html
    counts = {span.split()[0].rstrip(":"): int(n.replace(",", "")) for n, span in re.findall(r"<b>([\d,]+)</b><span>([^<]+)</span>", html)}
    n = len(pd.read_csv(FX / "_truth" / f"{month}.csv"))
    assert counts["cleared"] + counts["for"] + counts["unmatched"] == n   # total rows are not counted as entries
    assert "Sub Total" not in html and "Grand Total" not in html


# ------------------------------------------------------------------ the shipped model against the generator truth
@needs_shipped
@pytest.mark.parametrize("month", MONTHS)
def test_shipped_tool_on_raw_messy_months_makes_no_wrong_clearance(month, tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "MODEL", SHIPPED)
    pr_path, b2b_path = _files(month)
    rc.run(str(pr_path), str(b2b_path), str(tmp_path / "r.csv"))
    rep = pd.read_csv(tmp_path / "r.csv", encoding="utf-8-sig").set_index("pr_row").sort_index()
    t = pd.read_csv(FX / "_truth" / f"{month}.csv").set_index("pr_row")
    c = rep.decision == "CLEAR"
    wrong = c & ((rep.gstr2b_row != t.gstr2b_row) | (t.gstr2b_row < 0))
    assert len(rep) == len(t) and int(wrong.sum()) == 0 and c.mean() > 0.8
