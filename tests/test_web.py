"""The local web demo (gstrecon.web) through Flask's test client: upload, run, download, the demo button, bad files,
the masked-mode warning, and that uploads are deleted after the run. Uses the tiny stub model (tests/test_core)."""
import io
import json
import re
import tempfile

import pandas as pd
import pytest

pytest.importorskip("flask")
openpyxl = pytest.importorskip("openpyxl")

import gstrecon.reconcile as rc  # noqa: E402
from gstrecon.generate import make_case  # noqa: E402

USER_COLS = ["supplier_gstin", "inv_no", "inv_date", "doc_type", "rate", "taxable", "igst", "cgst", "sgst"]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from test_core import _stub_model
    path, _ = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    work = tmp_path / "tmp"; work.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(work))  # so the test can see that uploads are deleted
    from gstrecon.web import create_app
    app = create_app(path)
    app.config["TESTING"] = True
    return app.test_client(), work


@pytest.fixture()
def month():
    c = make_case("w", 4712, "medium")
    pr = c.pr[USER_COLS].to_csv(index=False).encode()
    b2b = c.b2b[USER_COLS].rename(columns={"supplier_gstin": "GSTIN of supplier", "inv_no": "Invoice number"}).to_csv(index=False).encode()
    return c, pr, b2b


def _upload(cl, pr, b2b, alpha="0.05", pr_name="register.csv", b2b_name="gstr2b.csv", meta=None):
    data = {"alpha": alpha, "pr": (io.BytesIO(pr), pr_name), "b2b": (io.BytesIO(b2b), b2b_name)}
    if meta is not None:
        data["meta"] = (io.BytesIO(json.dumps(meta).encode()), "anon_meta.json")
    return cl.post("/run", data=data, content_type="multipart/form-data")


def _counts(html):
    return {span.split()[0]: int(n.replace(",", "")) for n, span in re.findall(r"<b>([\d,]+)</b><span>([^<]+)</span>", html)}


def test_index_shows_privacy_note_and_the_models_certified_targets(client):
    cl, _ = client
    html = cl.get("/").get_data(as_text=True)
    assert "No data leaves the machine" in html and "Try the demo data" in html
    assert 'value="0.05"' in html and 'value="0.01"' in html  # the stub model's certified targets


def test_upload_run_and_download(client, month):
    (cl, work), (c, pr, b2b) = client, month
    r = _upload(cl, pr, b2b)
    html = r.get_data(as_text=True)
    assert r.status_code == 200, html
    n = _counts(html)
    assert n["cleared"] + n["for"] + n["unmatched:"] == len(c.pr) and n["cleared"] > 0
    assert "s.17(5)" in html  # legal caveat whenever something is cleared
    assert "Masked mode" not in html
    assert list(work.iterdir()) == []  # uploads and the CSV deleted after the run
    token = re.search(r"/download/([\w-]+)", html).group(1)
    d = cl.get(f"/download/{token}")
    assert d.status_code == 200 and d.headers["Content-Disposition"].startswith("attachment")
    wb = openpyxl.load_workbook(io.BytesIO(d.data))
    assert {"Summary", "CLEAR", "REVIEW", "UNMATCHED PR", "UNMATCHED 2B"} <= set(wb.sheetnames)
    summary = [str(c.value) for row in wb["Summary"].iter_rows() for c in row]
    assert "register.csv" in summary and "gstr2b.csv" in summary  # the uploaded files' own names
    # the page's counts are the workbook's: CLEAR, REVIEW (proposed match not certified), UNMATCHED PR
    assert [wb[s].max_row - 1 for s in ("CLEAR", "REVIEW", "UNMATCHED PR")] == [n["cleared"], n["for"], n["unmatched:"]]


def test_demo_button_runs_every_demo_set(client):
    from gstrecon.web import DEMOS
    cl, work = client
    for key in DEMOS:
        r = cl.post("/demo", data={"demo": key, "alpha": "0.05"})
        assert r.status_code == 200, (key, r.get_data(as_text=True)[:500])
        assert "Download the Excel report" in r.get_data(as_text=True)
    assert cl.post("/demo", data={"demo": "nope", "alpha": "0.05"}).status_code == 400
    assert list(work.iterdir()) == []


def test_bad_files_are_refused_with_a_message(client, month):
    (cl, work), (_, pr, b2b) = client, month
    r = _upload(cl, pr, b2b, pr_name="register.txt")
    assert r.status_code == 400 and "unsupported file type" in r.get_data(as_text=True)
    r = _upload(cl, b"name,amount\nfoo,1\n", b2b)
    assert r.status_code == 400 and "Could not run" in r.get_data(as_text=True)
    r = _upload(cl, b"\x00\x01 not a spreadsheet", b2b, pr_name="register.xlsx")
    assert r.status_code == 400 and "Could not run" in r.get_data(as_text=True)
    r = cl.post("/run", data={"alpha": "0.05", "b2b": (io.BytesIO(b2b), "gstr2b.csv")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "choose both files" in r.get_data(as_text=True)
    r = _upload(cl, pr, b2b, alpha="0.001")  # not certified for the stub model
    assert r.status_code == 400 and "not certified" in r.get_data(as_text=True)
    assert cl.get("/download/not-a-token").status_code == 404
    assert list(work.iterdir()) == []


def test_masked_inputs_show_the_warning(client, month):
    (cl, _), (_, pr, b2b) = client, month
    html = _upload(cl, pr, b2b, meta={"invoice_numbers_masked": True}).get_data(as_text=True)
    assert "Masked mode" in html and "not validated on masked invoice numbers" in html


def test_empty_and_oversized_uploads_get_a_plain_message(client, month):
    (cl, work), (_, pr, b2b) = client, month
    r = _upload(cl, b"", b2b)
    assert r.status_code == 400 and "register.csv is empty" in r.get_data(as_text=True)
    cl.application.config["MAX_CONTENT_LENGTH"] = 1024
    r = _upload(cl, pr, b2b)
    assert r.status_code == 413 and "too large for this demo" in r.get_data(as_text=True)
    assert list(work.iterdir()) == []


def test_buttons_show_progress_while_a_run_is_working(client):
    cl, _ = client
    html = cl.get("/").get_data(as_text=True)
    assert html.count('onsubmit="busy(this)"') == 2 and "function busy" in html


def _money(html, label_start):
    """The ₹ figure of the stat box whose label starts with label_start."""
    m = re.search(r"<b>₹([\d,.]+)</b><span>" + re.escape(label_start), html)
    return float(m.group(1).replace(",", ""))


def test_summary_shows_money_at_stake_suppliers_and_the_promise(client, month):
    (cl, _), (c, pr, b2b) = client, month
    html = _upload(cl, pr, b2b).get_data(as_text=True)
    itc = c.pr.igst.abs() + c.pr.cgst.abs() + c.pr.sgst.abs()
    cleared, stake = _money(html, "ITC cleared"), _money(html, "ITC at stake")
    assert abs(cleared + stake - itc.sum()) < 1.0  # every rupee is either cleared or at stake
    assert "What “cleared” promises" in html and "At most 1 in 20 cleared entries" in html  # stub target 5%
    assert "Suppliers with the most credit at stake" in html and html.count("<td class=\"why\">") > 0
    sup = re.search(r"Top (\d+) of (\d+) suppliers", html)
    assert sup and int(sup.group(2)) == c.pr.supplier_gstin.nunique() and int(sup.group(1)) == min(20, int(sup.group(2)))
    assert "Held for review" in html and ("Cleared: confidence" in html)


def test_csv_download_has_every_entry_and_its_reason(client, month):
    (cl, _), (c, pr, b2b) = client, month
    html = _upload(cl, pr, b2b).get_data(as_text=True)
    token = re.search(r"/download/([\w-]+)", html).group(1)
    d = cl.get(f"/download/{token}/csv")
    assert d.status_code == 200 and d.headers["Content-Disposition"].startswith("attachment")
    import pandas as pd
    rep = pd.read_csv(io.BytesIO(d.data), encoding="utf-8-sig")
    assert len(rep) == len(c.pr) and "why" in rep.columns and rep.why.notna().all()
    assert (rep.why.str.startswith("Cleared:") == (rep.decision == "CLEAR")).all()
    assert cl.get("/download/nope/csv").status_code == 404


def test_a_result_can_be_shown_again_and_unknown_results_go_home(client, month):
    (cl, _), (_, pr, b2b) = client, month
    html = _upload(cl, pr, b2b).get_data(as_text=True)
    token = re.search(r"/download/([\w-]+)", html).group(1)
    again = cl.get(f"/result/{token}").get_data(as_text=True)
    assert _counts(again) == _counts(html)
    r = cl.get("/result/not-a-token")
    assert r.status_code == 302


def test_every_ui_string_exists_in_hindi_with_the_same_placeholders():
    import string
    from gstrecon.web import DEMOS, T
    f = lambda t: sorted(x[1] for x in string.Formatter().parse(t) if x[1])  # noqa: E731
    assert set(T["en"]) == set(T["hi"])
    for k, en in T["en"].items():
        if isinstance(en, str):
            assert f(en) == f(T["hi"][k]), k
    assert set(T["hi"]["demos"]) == set(DEMOS)


def test_hindi_toggle_translates_the_page_the_reasons_and_the_csv(client, month):
    (cl, _), (c, pr, b2b) = client, month
    home = cl.get("/?lang=hi")
    h = home.get_data(as_text=True)
    assert '<html lang="hi">' in h and "मिलान करें" in h and 'hreflang="en"' in h and "lang=hi" in home.headers["Set-Cookie"]
    assert "डेमो महीना" in h and 'name="lang" value="hi"' in h
    data = {"alpha": "0.05", "lang": "hi", "pr": (io.BytesIO(pr), "register.csv"), "b2b": (io.BytesIO(b2b), "gstr2b.csv")}
    html = cl.post("/run", data=data, content_type="multipart/form-data").get_data(as_text=True)
    assert "“स्वीकृत” का वादा क्या है" in html and "स्वीकृत: भरोसा" in html and "Cleared: confidence" not in html
    token = re.search(r"/download/([\w-]+)", html).group(1)
    en = cl.get(f"/result/{token}?lang=en").get_data(as_text=True)  # the same result, switched back to English
    assert "Cleared: confidence" in en and "स्वीकृत: भरोसा" not in en
    import pandas as pd
    hi = pd.read_csv(io.BytesIO(cl.get(f"/download/{token}/csv?lang=hi").data), encoding="utf-8-sig")
    assert len(hi) == len(c.pr) and hi.why.str.contains("[ऀ-ॿ]").all()
    demo = cl.post("/demo", data={"demo": "demo", "alpha": "0.05", "lang": "hi"}).get_data(as_text=True)
    assert "परिणाम: डेमो महीना" in demo


def _err(html):
    m = re.search(r'<div class="card err"><b>[^<]*</b>(.*?)(?:<details>|</div>)', html, re.S)
    return m.group(1).strip() if m else ""


def test_plain_messages_for_common_upload_mistakes(client, month):
    from pathlib import Path
    (cl, work), (c, pr, b2b) = client, month
    portal_json = (Path(__file__).parent / "fixtures" / "gstr2b_portal_v4_totals.json").read_bytes()
    r = _upload(cl, portal_json, b2b, pr_name="GSTR2B.json")                       # files swapped
    assert r.status_code == 400 and "Swap the two files" in _err(r.get_data(as_text=True))
    r = _upload(cl, pr, pr)                                                         # same file twice
    assert r.status_code == 400 and "same file twice" in _err(r.get_data(as_text=True))
    no_date = c.pr[USER_COLS].drop(columns="inv_date").to_csv(index=False).encode()
    e = _err(_upload(cl, no_date, b2b).get_data(as_text=True))                     # a needed column is missing
    assert "the purchase register (register.csv) is missing columns we need: invoice date" in e
    assert "Columns we found: supplier_gstin" in e and "inv_date" not in e.split("Columns we found")[0]
    r = _upload(cl, pr.split(b"\n")[0] + b"\n", b2b)                                 # headings, no entries
    assert r.status_code == 400 and "has column headings but no invoice entries" in _err(r.get_data(as_text=True))
    html = _upload(cl, b"\x00\x01 not a spreadsheet", b2b, pr_name="register.xlsx").get_data(as_text=True)
    assert "could not be opened as an Excel workbook" in _err(html) and "Technical detail" in html
    hi = {"alpha": "0.05", "lang": "hi", "pr": (io.BytesIO(no_date), "register.csv"), "b2b": (io.BytesIO(b2b), "gstr2b.csv")}
    e = _err(cl.post("/run", data=hi, content_type="multipart/form-data").get_data(as_text=True))
    assert "खरीद रजिस्टर (register.csv) में ज़रूरी कॉलम नहीं मिले: इनवॉइस तारीख" in e   # the same message in Hindi
    assert list(work.iterdir()) == []


def test_friendly_messages_cover_the_tools_own_errors():
    from gstrecon.web import T, friendly
    names = {"C:/x/gstr2b.xlsx": ("b2b", "gstr2b.xlsx")}
    for lang in T:
        t = T[lang]
        assert friendly("C:/x/gstr2b.xlsx: no GSTR-2B table (B2B, ...)", names, lang)["text"] == \
            t["err_no2b"].format(file=t["the_b2b"].format(name="gstr2b.xlsx"))
        assert friendly("C:/x/gstr2b.xlsx: could not find a header row (looked for ...)", names, lang)["text"] == \
            t["err_header"].format(file=t["the_b2b"].format(name="gstr2b.xlsx"))
        assert friendly("UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9", {}, lang)["text"].startswith(
            t["err_text"].split("{file}")[0])
        assert friendly("alpha=0.02 is not certified for this model", {}, lang)["text"] == t["err_alpha"]
        assert friendly("something unexpected", {}, lang) == dict(text=t["err_generic"], detail="something unexpected")


def test_warnings_when_the_files_do_not_belong_together(client, month):
    (cl, _), (c, pr, b2b) = client, month
    other = make_case("o", 9911, "medium")  # another buyer: no supplier in common
    b2b_other = other.b2b[USER_COLS].to_csv(index=False).encode()
    html = _upload(cl, pr, b2b_other).get_data(as_text=True)
    assert "None of the suppliers in the purchase register appear in this GSTR-2B" in html
    late = c.pr[USER_COLS].assign(inv_date=c.pr.inv_date + pd.Timedelta(days=120)).to_csv(index=False).encode()
    html = _upload(cl, late, b2b).get_data(as_text=True)
    assert "Most invoices in the purchase register are from" in html
    assert "Please check" not in _upload(cl, pr, b2b).get_data(as_text=True)  # matching files: no warning
