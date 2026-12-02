"""Privacy audit of the anonymised path: anonymise identifiable files (client-named files, supplier names in a
'Particulars' and a 'Narration' column and in the GSTR-2B trade names), reconcile with --xlsx, and check that no
original GSTIN, PAN, name or file name appears anywhere (inputs, CSV report, every workbook cell); with
--mask-invoice-numbers, no original invoice number either. Decisions must match the run on the original files."""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_fixtures as MF  # noqa: E402
import gstrecon.reconcile as rc  # noqa: E402
from gstrecon.anonymise import anonymise_files, mask_invoice  # noqa: E402

openpyxl = pytest.importorskip("openpyxl")
NAMES = ["Krishna Agencies Pvt Ltd", "Sai Industries & Co", "Shree Ganesh Traders", "Om Sai Enterprises"]
CLIENT_FILE_WORDS = ["AcmeClient", "PurchaseRegister_Apr26", "GSTR2B_042026"]


@pytest.fixture()
def model(tmp_path, monkeypatch):
    from test_core import _stub_model
    path, _ = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    return path


@pytest.fixture()
def identifiable(tmp_path):
    c = MF.fixture_case()
    gst = sorted(set(c.pr.supplier_gstin) | set(c.b2b.supplier_gstin))
    name = {g: f"{NAMES[k % len(NAMES)]} {k}" for k, g in enumerate(gst)}
    plain = c.pr[["supplier_gstin", "inv_no", "inv_date", "taxable", "igst", "cgst", "sgst", "rate"]].copy()
    plain.insert(1, "Particulars", plain.supplier_gstin.map(name))
    plain["Narration"] = "Bill from " + plain["Particulars"]
    f_pr = tmp_path / "AcmeClient_PurchaseRegister_Apr26.csv"; plain.to_csv(f_pr, index=False)
    f_2b = tmp_path / "AcmeClient_GSTR2B_042026.json"; MF.write_2b_json(c.b2b, f_2b, "v3")
    d = json.loads(f_2b.read_text())
    for sec in d["data"]["docdata"].values():
        for s in sec:
            s["trdnm"] = name[s["ctin"]]
    f_2b.write_text(json.dumps(d))
    secrets = dict(gstin=set(gst), pan={g[2:12] for g in gst}, name=set(name.values()) | set(NAMES),
                   file=set(CLIENT_FILE_WORDS), invoice=set(c.pr.inv_no.astype(str)) | set(c.b2b.inv_no.astype(str)))
    return f_pr, f_2b, secrets


def _all_text(paths) -> str:
    out = []
    for p in map(Path, paths):
        out.append(p.name)
        if p.suffix == ".xlsx":
            wb = openpyxl.load_workbook(p)
            for ws in wb.worksheets:
                out.append(ws.title)
                for row in ws.iter_rows(values_only=True):
                    out.extend(str(v) for v in row if v is not None)
            out.extend(str(v) for v in (wb.properties.title, wb.properties.creator, wb.properties.subject) if v)
        else:
            out.append(p.read_text(encoding="utf-8-sig"))
    return "\n".join(out)


def _decisions(rep):
    r = pd.read_csv(rep, encoding="utf-8-sig").sort_values("pr_row")
    return list(zip(r.decision, r.gstr2b_row))


@pytest.mark.parametrize("mask", [False, True])
def test_anonymised_path_leaks_nothing_and_keeps_decisions(model, identifiable, tmp_path, mask):
    f_pr, f_2b, secrets = identifiable
    rc.run(str(f_pr), str(f_2b), str(tmp_path / "orig.csv"))
    out = anonymise_files(str(f_pr), str(f_2b), str(tmp_path / "anon"), key="privacy-test-key", mask_invoices=mask)
    assert {Path(p).name for p in out.values()} == {"anon_pr.csv", "anon_b2b.csv"}      # no client words in file names
    rep, x = tmp_path / "rep.csv", tmp_path / "rep.xlsx"
    rc.run(out["pr"], out["b2b"], str(rep), xlsx=str(x))
    text = _all_text([out["pr"], out["b2b"], rep, x])
    kinds = ["gstin", "pan", "name", "file"] + (["invoice"] if mask else [])
    # long identifiers: anywhere, even inside other text; invoice numbers (often short digit strings that also occur
    # inside amounts, e.g. 2610 in 26100.00) as whole tokens: a cell, a CSV field, or a word in a reason like '(A vs B)'
    tokens = set(re.split(r"[\s,;()\"']+", text))
    for kind in kinds:
        leaked = sorted(v for v in secrets[kind] if v and (v in tokens if kind == "invoice" else v in text))
        assert not leaked, f"{kind} leaked: {leaked[:5]}"
    assert _decisions(rep) == _decisions(tmp_path / "orig.csv")                       # same decisions as on the originals
    summ = pd.read_excel(x, sheet_name="Summary")
    files = dict(zip(summ.Item, summ.Value))
    assert files["Purchase register file"] == "anon_pr.csv" and files["GSTR-2B file"] == "anon_b2b.csv"


def test_certified_on_records_no_path(model, identifiable, tmp_path):
    f_pr, f_2b, _ = identifiable
    out = anonymise_files(str(f_pr), str(f_2b), str(tmp_path / "anon"), key="k")
    lab = tmp_path / "AcmeClient_labels.csv"
    pd.DataFrame({"pr_row": [0, 1], "gstr2b_row": [-1, -1]}).to_csv(lab, index=False)
    rc.certify(out["pr"], out["b2b"], str(lab), 0.05)
    on = rc.load_model(rc.MODEL)["certified_on"]
    assert "Acme" not in on and "labels sha256" in on


def test_invoice_masking_keeps_structure():
    k = b"key"
    a, b = mask_invoice("INV/2025-26/0042", k), mask_invoice("INV/2025-26/0042", k)
    assert a == b and a != "INV/2025-26/0042" and "2025-26" in a and a.count("/") == 2 and a.endswith(a[-4:]) and "00" in a
    t1, t2 = mask_invoice("A1264", k), mask_invoice("A1266", k)          # one-character typo stays one character
    assert sum(x != y for x, y in zip(t1, t2)) == 1 and len(t1) == len(t2) == 5
    assert mask_invoice("a1264", k) == mask_invoice("A1264", k).lower()   # case kept
    assert mask_invoice(None, k) is None and mask_invoice("", k) == ""
    assert mask_invoice("A1264", b"other") != t1                          # keyed


def test_masked_inputs_warn_strict_mode_refuses_and_masked_certificate_clears_the_warning(model, identifiable, tmp_path, capsys):
    """The shipped certificate was computed on unmasked invoice numbers, so masked runs say so (console and workbook);
    --strict-masked clears nothing; certifying on masked reviewed data removes the warning (and the reverse warns)."""
    f_pr, f_2b, _ = identifiable
    out = anonymise_files(str(f_pr), str(f_2b), str(tmp_path / "m"), key="k", mask_invoices=True)
    assert json.loads((tmp_path / "m" / "anon_meta.json").read_text())["invoice_numbers_masked"] is True
    rc.run(out["pr"], out["b2b"], str(tmp_path / "r.csv"), xlsx=str(tmp_path / "r.xlsx"))
    assert "certificate not validated on masked invoice numbers" in capsys.readouterr().out
    summ = pd.read_excel(tmp_path / "r.xlsx", sheet_name="Summary")
    assert summ.Item.iloc[0] == "WARNING" and "re-certify on masked reviewed data" in summ.Value.iloc[0]
    rc.run(out["pr"], out["b2b"], str(tmp_path / "s.csv"), strict_masked=True)
    assert (pd.read_csv(tmp_path / "s.csv", encoding="utf-8-sig").decision == "REFER").all()
    # certify on masked reviewed data -> masked runs no longer warn; unmasked inputs now do
    lab = tmp_path / "lab.csv"
    pd.DataFrame({"pr_row": range(5), "gstr2b_row": [-1] * 5}).to_csv(lab, index=False)
    rc.certify(out["pr"], out["b2b"], str(lab), 0.05)
    assert rc.load_model(rc.MODEL)["certified_on_masked"] is True
    capsys.readouterr()
    rc.run(out["pr"], out["b2b"], str(tmp_path / "t.csv"))
    assert "WARNING" not in capsys.readouterr().out
    plain = anonymise_files(str(f_pr), str(f_2b), str(tmp_path / "p"), key="k", mask_invoices=False)
    rc.run(plain["pr"], plain["b2b"], str(tmp_path / "u.csv"))
    assert "certified on masked invoice numbers" in capsys.readouterr().out


def _invoice_numbers():
    """Every invoice number in the demo month and the real-file fixtures (both sides)."""
    import pandas as pd
    import gstrecon.reconcile as rc
    vals = set()
    for f in ["demo/purchase_register.csv", "demo/gstr2b_B2B.csv", "tests/fixtures/purchase_register_tally.csv",
              "tests/fixtures/gstr2b_portal_v4_totals.json", "tests/fixtures/purchase_register_busy.xlsx",
              "tests/fixtures/gstr2b_portal.xlsx"]:
        vals |= {str(v) for v in rc.read_ledger(str(Path(__file__).resolve().parents[1] / f))["inv_no"] if isinstance(v, str) and v}
    return sorted(vals)


def test_masking_preserves_every_equivalence_the_tool_uses():
    """Property: for random keys, two invoice numbers are equal (raw, case-folded, look-alike-folded, normalised, numeric
    core) after masking exactly when they were before: masking neither loses nor creates a match signal. A look-alike
    link created by masking caused a wrong clearance on the demo month before 28 Nov 2026 (NOTES.md, hgb50-tool)."""
    import random as rnd
    from gstrecon.normalize import _CONF, digits_key, norm_invno
    vals = _invoice_numbers()
    assert len(vals) > 500
    relations = {"raw": lambda s: s, "upper": lambda s: s.upper(), "lookalike": lambda s: s.upper().translate(_CONF),
                 "norm_invno": norm_invno, "digits_key": digits_key}

    def partition(f, xs):
        groups = {}
        for x in xs:
            groups.setdefault(f(x), set()).add(x)
        return {frozenset(g) for g in groups.values()}

    keys = ["k", "k3", "privacy-test-key"] + [f"rnd-{rnd.Random(i).getrandbits(64):x}" for i in range(17)]
    for key in keys:
        kb = key.encode()
        back = {mask_invoice(v, kb): v for v in vals}
        assert len(back) == len(vals), key  # injective on the data
        for name, f in relations.items():
            after = {frozenset(back[m] for m in g) for g in partition(f, list(back))}
            assert after == partition(f, vals), (key, name)
