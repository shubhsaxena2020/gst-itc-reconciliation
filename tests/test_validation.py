"""The real-data validation pipeline on synthetic stand-ins for a firm's export (tests/fixtures/validation, built by
scripts/make_validation_fixtures.py from registered fresh seeds): the anonymiser the firm runs and the frozen-model
validation. Uses the shipped model read-only."""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import anonymise_for_validation as AV  # noqa: E402
import validate_real as VR  # noqa: E402
import gstrecon.reconcile as rc  # noqa: E402
from gstrecon.reconcile import read_ledger  # noqa: E402

pytest.importorskip("openpyxl")
FX = ROOT / "tests" / "fixtures" / "validation"
MONTHS = sorted(d.name for d in FX.iterdir() if re.fullmatch(r"\d{4}-\d{2}", d.name))
MODEL = ROOT / "models" / "recon_model.joblib"


def _model_loads() -> bool:
    try:
        rc.load_model(MODEL)
        return True
    except Exception:  # pickled with the scikit-learn of .venv-model; reproduce.sh runs this file there too
        return False


needs_model = pytest.mark.skipif(not _model_loads(), reason="shipped model loads only in .venv-model (see reproduce.sh)")


def _inputs(month, root=FX):
    d = root / month
    out = dict(pr=next(d.glob("purchase_register.*")), b2b=next(d.glob("gstr2b.*")))
    lab = d / "reconciliation_outcome.csv"
    out["outcomes"] = lab if lab.exists() else None
    return out


def _anonymise(month, out_dir, key_file, root=FX, **kw):
    f = _inputs(month, root)
    return AV.prepare_month(month, f["pr"], f["b2b"], key_file, out_dir, outcomes=f["outcomes"], **kw)


@pytest.fixture(scope="module")
def upload(tmp_path_factory):
    base = tmp_path_factory.mktemp("upload")
    key = base / "firm_key.txt"
    for m in MONTHS:
        _anonymise(m, base / "validation_upload", key)
    return base / "validation_upload", key


@pytest.fixture(scope="module")
def report(upload, tmp_path_factory):
    out = tmp_path_factory.mktemp("report")
    return VR.validate(str(upload[0]), str(out), model_path=MODEL), out


def _raw_identifiers(month):
    """Independent of the anonymiser's own check: GSTINs, PANs, party names and phone numbers in the raw files."""
    f = _inputs(month)
    gst, words, phones = set(), set(), set()
    if f["pr"].suffix == ".csv":
        raw = pd.read_csv(f["pr"], header=None, dtype=str).fillna("")
    else:
        raw = pd.read_excel(f["pr"], header=None, dtype=str).fillna("")
    for v in raw.to_numpy().ravel():
        v = str(v).upper()
        gst.update(re.findall(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]{3}", v))
        if re.search(r"(TRADERS|ENTERPRISES|PVT LTD|& SONS|INDUSTRIES|AGENCIES)$", v):
            words.update(w for w in v.split() if len(w) >= 4 and w not in AV.COMMON)
        if re.fullmatch(r"9\d{9}", v):
            phones.add(v)
    text = f["b2b"].read_text(encoding="utf-8", errors="ignore") if f["b2b"].suffix == ".json" else ""
    gst.update(re.findall(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]{3}", text))
    return gst, {g[2:12] for g in gst}, words, phones


# ------------------------------------------------------------------ anonymiser
@pytest.mark.parametrize("month", MONTHS)
def test_labels_resolved_from_the_firms_outcome_match_the_truth(upload, month):
    t = pd.read_csv(FX / "_truth" / f"{month}.csv")
    o = pd.read_csv(upload[0] / month / "outcomes.csv")
    expected = t.gstr2b_row.where(t.kind == "match", -1)  # the firm marks the second copy of a duplicate as invalid
    assert len(o) == len(t)
    assert (o.gstr2b_row.to_numpy() == expected.to_numpy()).all()
    assert (o.status != "unknown").all()


@pytest.mark.parametrize("month", MONTHS)
def test_upload_carries_no_raw_identifier_and_only_allowed_columns(upload, month):
    d = upload[0] / month
    assert sorted(p.name for p in d.iterdir()) == ["anon_b2b.csv", "anon_meta.json", "anon_pr.csv", "outcomes.csv",
                                                   "self_check.json"]
    assert list(pd.read_csv(d / "anon_pr.csv").columns) == AV.KEEP
    assert set(pd.read_csv(d / "anon_b2b.csv").columns) <= set(AV.KEEP_2B)
    gst, pans, words, phones = _raw_identifiers(month)
    assert len(gst) > 20 and len(words) > 10
    text = "\n".join(p.read_text(encoding="utf-8").upper() for p in d.iterdir())
    for s in gst | pans | words | phones:
        assert s not in text, "a raw identifier reached the upload"
    assert "SYNTHETIC" not in text and "GANESH" not in text  # the company title row
    assert json.loads((d / "self_check.json").read_text())["passed"] is True


@pytest.mark.parametrize("month", ["2026-04", "2026-05"])
def test_amounts_dates_and_rows_are_kept(upload, month):
    f = _inputs(month)
    raw = read_ledger(str(f["pr"]))
    raw = raw[rc.entry_rows(raw)].reset_index(drop=True)
    anon = read_ledger(str(upload[0] / month / "anon_pr.csv"))
    assert len(anon) == len(raw)
    for c in ("taxable", "igst", "cgst", "sgst", "itc", "rate"):
        assert np.allclose(anon[c].to_numpy(float), raw[c].to_numpy(float))
    day = lambda s: pd.to_datetime(s).dt.strftime("%Y-%m-%d").fillna("")  # noqa: E731
    assert (day(anon.inv_date) == day(raw.inv_date)).all()
    assert (anon.inv_no.astype(str) == raw.inv_no.astype(str)).all()  # kept unless masking is asked for


def test_same_key_gives_the_same_replacements_and_another_key_does_not(upload, tmp_path):
    _anonymise("2026-04", tmp_path / "again", upload[1])
    _anonymise("2026-04", tmp_path / "other", tmp_path / "other_key.txt")
    first = pd.read_csv(upload[0] / "2026-04" / "anon_pr.csv", dtype=str)
    again = pd.read_csv(tmp_path / "again" / "2026-04" / "anon_pr.csv", dtype=str)
    other = pd.read_csv(tmp_path / "other" / "2026-04" / "anon_pr.csv", dtype=str)
    assert first.equals(again)
    assert (first.supplier_gstin.dropna() != other.supplier_gstin.dropna()).all()
    meta = [json.loads((upload[0] / m / "anon_meta.json").read_text())["key_fingerprint"] for m in MONTHS]
    assert len(set(meta)) == 1 and upload[1].read_text().strip() not in json.dumps(meta)


def _copy_month(month, tmp_path):
    root = tmp_path / "raw"
    shutil.copytree(FX / month, root / month)
    (tmp_path / "k.txt").write_text("5" * 64)  # a fixed key: masked output is the same on every run
    return root


def test_names_inside_invoice_numbers_are_refused_unless_masked(tmp_path):
    root = _copy_month("2026-04", tmp_path)
    p = root / "2026-04" / "purchase_register.csv"
    raw = pd.read_csv(p, header=None, dtype=str, keep_default_na=False)
    hdr = 4
    for r in range(hdr + 1, hdr + 6):  # five invoices now start with the supplier's surname, as some suppliers number them
        surname = raw.iloc[r, 1].split()[0]
        raw.iloc[r, 4] = f"{surname.upper()}/{r:03d}"
        raw.iloc[r, 15] = raw.iloc[r, 4]   # the firm's matched-2B column names the same number
    raw.to_csv(p, header=False, index=False)
    with pytest.raises(SystemExit) as e:
        _anonymise("2026-04", tmp_path / "up", tmp_path / "k.txt", root=root)
    assert e.value.code == 2 and not (tmp_path / "up" / "2026-04").exists()
    _anonymise("2026-04", tmp_path / "up", tmp_path / "k.txt", root=root, mask=True)
    out = (tmp_path / "up" / "2026-04" / "anon_pr.csv").read_text(encoding="utf-8").upper()
    assert not any(raw.iloc[r, 1].split()[0].upper() in out for r in range(hdr + 1, hdr + 6))
    assert json.loads((tmp_path / "up" / "2026-04" / "anon_meta.json").read_text())["invoice_numbers_masked"] is True


def test_unknown_status_text_needs_a_status_map(tmp_path):
    root = _copy_month("2026-04", tmp_path)
    p = root / "2026-04" / "purchase_register.csv"
    raw = pd.read_csv(p, header=None, dtype=str, keep_default_na=False)
    raw.iloc[5:8, 14] = "Reco Done"
    raw.to_csv(p, header=False, index=False)
    with pytest.raises(SystemExit, match="status-map"):
        _anonymise("2026-04", tmp_path / "up", tmp_path / "k.txt", root=root)
    smap = tmp_path / "status_map.json"; smap.write_text(json.dumps({"Reco Done": "matched"}))
    meta = _anonymise("2026-04", tmp_path / "up", tmp_path / "k.txt", root=root, status_map=str(smap))
    assert meta["outcome_status_counts"]["unknown"] == 0


def test_month_label_cannot_carry_a_name(tmp_path):
    f = _inputs("2026-04")
    with pytest.raises(SystemExit, match="month"):
        AV.prepare_month("AcmeClient", f["pr"], f["b2b"], tmp_path / "k.txt", tmp_path / "up")


def test_without_an_outcome_every_row_is_unknown(tmp_path):
    root = _copy_month("2026-04", tmp_path)
    p = root / "2026-04" / "purchase_register.csv"
    raw = pd.read_csv(p, header=None, dtype=str, keep_default_na=False)
    raw = raw.drop(columns=[14, 15]); raw.to_csv(p, header=False, index=False)
    meta = _anonymise("2026-04", tmp_path / "up", tmp_path / "k.txt", root=root)
    assert meta["outcome_source"] == "none" and meta["outcome_status_counts"]["unknown"] == meta["pr_entries"]


# ------------------------------------------------------------------ validation
def test_size_rules():
    assert [VR.need_certify(a) for a in (0.01, 0.005, 0.001)] == [230, 460, 2302]
    assert [VR.need_test(a) for a in (0.01, 0.005, 0.001)] == [299, 598, 2995]
    for n in (300, 3000):
        lo, hi, up = VR.clopper_pearson(0, n)
        assert lo == 0 and abs(up - (1 - 0.05 ** (1 / n))) < 1e-9 and hi > up
    lo, hi, _ = VR.clopper_pearson(5, 1000)
    assert lo < 0.005 < hi


@needs_model
def test_frozen_decisions_are_the_tools_own(upload, report, tmp_path, monkeypatch):
    """validate_real must judge exactly what `python -m gstrecon.reconcile run` would do on the same files."""
    monkeypatch.setattr(rc, "MODEL", MODEL)
    M = rc.load_model(MODEL)
    for month in ("2026-05", "2026-09"):
        d = upload[0] / month
        rc.run(str(d / "anon_pr.csv"), str(d / "anon_b2b.csv"), str(tmp_path / f"{month}.csv"))
        tool = pd.read_csv(tmp_path / f"{month}.csv").set_index("pr_row").sort_index()
        m = VR.load_month(d, M["scorer"])
        mine = VR.frozen_decisions(M, [m], M["alpha"])
        assert (tool.decision.eq("CLEAR").to_numpy() == mine).all()
        assert (tool.gstr2b_row.to_numpy() == np.where(m["a"] >= 0, m["a"], -1)).all()


@needs_model
def test_error_counts_agree_with_the_generator_truth(upload, report):
    """With duplicate copies treated as one document, the firm-label error count equals the paper's definition."""
    R, _ = report
    M = rc.load_model(MODEL)
    ms = [VR.load_month(upload[0] / m, M["scorer"]) for m in MONTHS]
    truth = np.concatenate([pd.read_csv(FX / "_truth" / f"{m}.csv").gstr2b_row.to_numpy() for m in MONTHS])
    a = VR.concat(ms, "a").astype(int)
    for alpha in sorted(M["thresholds"], reverse=True):
        clear = VR.frozen_decisions(M, ms, alpha)
        false = int((clear & ~((a == truth) & (truth >= 0))).sum())
        assert R["frozen"][str(alpha)]["false_clearances"] == false
        assert R["frozen"][str(alpha)]["cleared"] == int(clear.sum())


@needs_model
def test_report_is_aggregate_and_the_model_is_untouched(upload, report):
    R, out = report
    from gstrecon.xlsx_report import model_sha
    assert model_sha(MODEL) == R["model"]["sha256_16"]
    for f in ("REPORT.md", "report.json"):
        text = (out / f).read_text(encoding="utf-8")
        assert not re.search(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]{3}", text)  # not even anonymised GSTINs
    T = R["time_split"]
    assert T["calibration_months"] == MONTHS[:3] and T["evaluation_months"] == MONTHS[3:]
    assert T["alphas"]["0.01"]["certified"] and not T["alphas"]["0.001"]["certified"]  # 1,130 proposals < 3,453
    for a, s in R["sizes"].items():
        assert s["certify_needs"] == VR.need_certify(float(a))
    dis = pd.read_csv(out / "disagreements.csv")
    assert set(dis.columns) >= {"month", "pr_row", "kind"} and not dis.astype(str).apply(
        lambda c: c.str.contains(r"\d{2}[A-Z]{5}\d{4}", regex=True)).any().any()


def test_validation_generates_no_synthetic_month():
    src = (ROOT / "scripts" / "validate_real.py").read_text(encoding="utf-8")
    assert "make_case" not in src and "make_cases" not in src and "save_model" not in src
