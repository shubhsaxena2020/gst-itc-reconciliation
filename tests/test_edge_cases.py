"""Edge cases for the modules real files pass through: GSTIN checks, invoice-number normalisation, the ledger reader,
matchers, the anonymiser and the reconcile command (malformed GSTINs, Unicode and whitespace, empty months, zero-tax
lines, credit notes)."""
import random

import numpy as np
import pandas as pd
import pytest

from gstrecon.features import EXTRA_FEATURES, FEATURES, build
from gstrecon.generate import Case, make_case
from gstrecon.gstin import check_char, correct_single_error, is_valid, make_gstin, pan_of
from gstrecon.normalize import digits_key, gstin_variants, norm_invno, prepare

G1 = "27AAPFU0939F1ZV"  # published sample GSTIN (valid)
G2 = "29AAGCB7383J1Z4"


# ------------------------------------------------------------------ gstin
@pytest.mark.parametrize("g", [None, "", "   ", "27AAPFU0939F1Z", "27AAPFU0939F1ZVX", "27-APFU0939F1ZV", "27AAPFU0939F1ZÜ",
                               "27AAPFU0939F0ZV", "27AAPFU0939F1YV"])
def test_is_valid_rejects_malformed(g):
    assert is_valid(g) is False


def test_is_valid_normalises_case_and_whitespace():
    assert is_valid(" " + G1.lower() + "\t") and pan_of(G1) == "AAPFU0939F" and pan_of("27AB") == ""


def test_correct_single_error_edges():
    assert correct_single_error(G1) == []                      # already valid
    assert correct_single_error(G1[:14]) == [] and correct_single_error(None) == []
    bad = G1[:5] + ("X" if G1[5] != "X" else "Y") + G1[6:]
    assert G1 in correct_single_error(bad)
    assert all(is_valid(c) for c in correct_single_error("27AAPFU0939F1Z-"))  # symbol in the check position
    assert gstin_variants(G1) == (G1,) and gstin_variants(bad)[0] == bad and G1 in gstin_variants(bad)


def test_check_char_matches_generated_gstins():
    rng = random.Random(3)
    for _ in range(50):
        g = make_gstin(rng, "09")
        assert is_valid(g) and check_char(g[:14]) == g[14]


# ------------------------------------------------------------------ invoice numbers
def test_norm_invno_whitespace_and_case():
    assert norm_invno(" inv-0042 ") == norm_invno("INV-0042") == norm_invno("INV - 0042")
    assert norm_invno(None) == "" and norm_invno("") == "" and digits_key("") == ""


def test_norm_invno_invisible_and_unicode_digits():
    """Copy-paste artefacts must not change the key: zero-width characters, full-width and Devanagari digits."""
    assert norm_invno("INV​0042") == norm_invno("INV0042")
    assert norm_invno("INV﻿0042") == norm_invno("INV0042")
    assert norm_invno("INV００４２") == norm_invno("INV0042")        # full-width 0042
    assert norm_invno("INV००४२") == norm_invno("INV0042")        # Devanagari 0042
    assert digits_key("INV４２") == "42"


def test_digits_key_ocr_lookalikes_only_next_to_digits():
    assert digits_key("INV-O42") == "42" and digits_key("SO-1O5") == "105" and digits_key("BOX") == ""


# ------------------------------------------------------------------ prepare / features on messy rows
def _ledger(rows):
    cols = ["supplier_gstin", "inv_no", "inv_date", "taxable", "igst", "cgst", "sgst", "itc", "rate", "doc_type", "total"]
    df = pd.DataFrame(rows, columns=cols)
    df["true_2b"] = -1; df["kind"] = "unknown"; df["noise"] = ""; df["counterpart"] = -1
    return df


def _row(g, inv, taxable=1000.0, rate=18, doc="INV", date="2026-04-02"):
    itc = round(abs(taxable) * rate / 100, 2) * (1 if taxable >= 0 else -1)
    return [g, inv, date, taxable, 0.0, itc / 2, itc / 2, itc, rate, doc, taxable + itc]


def test_prepare_tolerates_missing_gstin_and_invoice_number():
    df = _ledger([_row(np.nan, np.nan), _row(G1, "A-1")])
    P = prepare(df)
    assert list(P.gstin_ok) == [False, True] and P.supplier_gstin.iloc[0] == "" and P.inv_norm.iloc[0] == ""


def test_missing_invoice_numbers_are_not_evidence_of_a_match():
    pr = _ledger([_row(G1, np.nan)]); b2b = _ledger([_row(G1, np.nan)])
    _, _, f = build(Case("t", "NA", (0, 0), pr, b2b), with_labels=False)
    r = f.iloc[0]
    assert r.inv_raw_eq == 0 and r.inv_norm_eq == 0 and r.inv_digits_eq == 0 and r.inv_sim == 0 and r.inv_jw == 0


def test_empty_months_give_empty_frames_with_every_feature():
    full = _ledger([_row(G1, "A-1")]); empty = _ledger([])
    for pr, b2b in [(empty, full), (full, empty), (empty, empty)]:
        _, _, f = build(Case("t", "NA", (0, 0), pr, b2b), with_labels=False)
        assert len(f) == 0 and set(FEATURES + EXTRA_FEATURES) <= set(f.columns)


def test_zero_tax_and_credit_note_features():
    pr = _ledger([_row(G1, "CN-7", taxable=-500.0, doc="CRN"), _row(G1, "EX-1", taxable=800.0, rate=0)])
    b2b = _ledger([_row(G1, "CN-7", taxable=-500.0, doc="CRN"), _row(G1, "EX-1", taxable=800.0, rate=0)])
    _, _, f = build(Case("t", "NA", (0, 0), pr, b2b), with_labels=False)
    same = f[f.i == f.j].set_index("i")
    assert same.loc[0, "sign_eq"] == 1 and same.loc[0, "doc_eq"] == 1 and same.loc[0, "tax_reldiff"] == 0
    assert same.loc[1, "rate_eq"] == 1 and same.loc[1, "itc_absdiff_log"] == 0 and np.isfinite(f[FEATURES + EXTRA_FEATURES].to_numpy(float)).all()
    cross = f[(f.i == 0) & (f.j == 1)].iloc[0]
    assert cross.sign_eq == 0 and cross.doc_eq == 0


# ------------------------------------------------------------------ matchers
def _pairs(rows):
    return pd.DataFrame(rows, columns=["i", "j"])


def test_one_to_one_resolves_competition_and_respects_the_floor():
    from gstrecon.matchers import one_to_one
    f = _pairs([(0, 0), (1, 0), (1, 1), (2, 2)])
    a, s = one_to_one(f, np.array([0.9, 0.8, 0.7, 0.01]), 3, 3)
    assert list(a) == [0, 1, -1] and s[0] == 0.9 and s[2] == 0  # row 1 yields j=0 to row 0; row 2 below the floor
    a, s = one_to_one(_pairs([]), np.zeros(0), 2, 2)
    assert list(a) == [-1, -1] and list(s) == [0, 0]


def test_greedy_and_rule_baselines():
    from gstrecon.matchers import exact_key, fuzzy, greedy_one_to_one, rule_based
    f = _pairs([(0, 0), (1, 0), (1, 1)])
    a, _ = greedy_one_to_one(f, np.array([0.5, 0.5, 0.4]), 2, np.array([True, True, True]))
    assert list(a) == [0, 1]  # stable tie-break: the first pair wins
    case = make_case("m", 4242, "high")
    pr, b2b, feats = build(case)
    true = pr.true_2b.to_numpy()
    for fn in (exact_key, rule_based, fuzzy):
        a, _ = fn(feats, len(pr), len(b2b))
        hit = a >= 0
        assert hit.any() and len(set(a[hit])) == hit.sum()          # one-to-one
        assert (a[hit] == true[hit]).mean() > 0.9                   # mostly right on what they accept
    # rule_based refuses a PR row that has two acceptable 2B rows
    amb = _pairs([(0, 0), (0, 1)]).assign(gstin_eq=1, inv_norm_eq=1, taxable_absdiff_log=0.0, rate_eq=1, date_diff=0)
    assert list(rule_based(amb, 1, 2)[0]) == [-1]


def test_fellegi_sunter_separates_matches():
    from gstrecon.matchers import FellegiSunter
    _, _, f = build(make_case("fs", 515, "medium"))
    post = FellegiSunter().fit(f).posterior(f)
    assert ((post >= 0) & (post <= 1)).all() and post[f.y == 1].mean() > post[f.y == 0].mean() + 0.5


# ------------------------------------------------------------------ anonymiser
def test_build_mapping_properties():
    from gstrecon.anonymise import build_mapping
    rng = random.Random(1)
    a = make_gstin(rng, "27"); b = a[:12] + "2Z" + check_char(a[:12] + "2Z")  # second registration, same PAN
    typo = a[:7] + ("1" if a[7] != "1" else "2") + a[8:]
    vals = [a, b, typo, "N/A", np.nan, "  " + a.lower() + " ", "27AAAAA0000A1ZZ"]
    m = build_mapping(vals, b"k1")
    assert is_valid(m[a]) and is_valid(m[b]) and m[a] != a and m[a][:2] == "27" and m[a][5] == a[5]
    assert m[a][2:12] == m[b][2:12]                                   # shared PAN stays shared
    assert sum(x != y for x, y in zip(m[typo], m[a])) == 1 and not is_valid(m[typo])  # same typo, still invalid
    assert len(m["N/A"]) == 3 and not is_valid(m["27AAAAA0000A1ZZ"])
    assert build_mapping(vals, b"k1") == m and build_mapping(vals, b"k2")[a] != m[a]


def test_anonymise_files_requires_a_gstin_column(tmp_path):
    from gstrecon.anonymise import anonymise_files
    pd.DataFrame({"invoice_no": ["1"]}).to_csv(tmp_path / "pr.csv", index=False)
    pd.DataFrame({"gstin": [G1]}).to_csv(tmp_path / "b2b.csv", index=False)
    with pytest.raises(SystemExit):
        anonymise_files(str(tmp_path / "pr.csv"), str(tmp_path / "b2b.csv"), str(tmp_path / "out"), "k")


# ------------------------------------------------------------------ ledger reader and the run command
def test_read_ledger_rate_strings_missing_values_and_credit_notes(tmp_path):
    from gstrecon.reconcile import read_ledger
    f = tmp_path / "pr.csv"
    pd.DataFrame({"GSTIN": [G1, G2, " " + G1.lower(), None], "Invoice No": ["A-1", None, "CN 3", "Z-9"],
                  "Invoice Date": ["02-04-2026", "03-04-2026", "garbage", "04-04-2026"],
                  "Taxable Value": ["1000", "500", "-200", ""], "IGST": [180, 0, -36, 0], "CGST": [0, 0, 0, 0],
                  "SGST": [0, 0, 0, 0], "Rate": ["18%", "0%", "18 %", None]}).to_csv(f, index=False)
    d = read_ledger(str(f))
    assert list(d.rate) == [18, 0, 18, 0] and d.taxable.iloc[3] == 0 and d.itc.iloc[1] == 0
    assert d.doc_type.iloc[2] == "CRN" and pd.isna(d.inv_date.iloc[2]) and str(d.inv_date.iloc[0]) == "2026-04-02"
    P = prepare(d.assign(true_2b=-1))
    assert P.inv_norm.iloc[1] == "" and P.supplier_gstin.iloc[2] == G1 and P.supplier_gstin.iloc[3] == ""


def test_run_handles_an_empty_register(tmp_path, monkeypatch):
    import gstrecon.reconcile as rc
    from test_core import _stub_model
    path, _ = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    cols = {"GSTIN": [], "Invoice No": [], "Invoice Date": [], "Taxable Value": [], "Tax Amount": []}
    pd.DataFrame(cols).to_csv(tmp_path / "pr.csv", index=False)
    pd.DataFrame({"GSTIN": [G1], "Invoice No": ["A-1"], "Invoice Date": ["2026-04-02"], "Taxable Value": [1000],
                  "Tax Amount": [180]}).to_csv(tmp_path / "b2b.csv", index=False)
    rc.run(str(tmp_path / "pr.csv"), str(tmp_path / "b2b.csv"), str(tmp_path / "rep.csv"))
    assert len(pd.read_csv(tmp_path / "rep.csv")) == 0
    # and an empty GSTR-2B: everything is referred as not found
    rc.run(str(tmp_path / "b2b.csv"), str(tmp_path / "pr.csv"), str(tmp_path / "rep2.csv"))
    rep = pd.read_csv(tmp_path / "rep2.csv")
    assert list(rep.decision) == ["REFER"] and rep.reason.iloc[0].startswith("Not found")


def test_read_ledger_keeps_invoice_numbers_as_text(tmp_path):
    """Numeric-looking invoice numbers must not become numbers ('00042' -> 42, or 42.0 when a cell is blank)."""
    from gstrecon.reconcile import read_ledger
    f = tmp_path / "pr.csv"
    f.write_text("GSTIN,Invoice No,Invoice Date,Taxable Value,Tax Amount\n"
                 f"{G1},00042,2026-04-02,1000,180\n{G1},,2026-04-03,500,90\n", encoding="utf-8")
    d = read_ledger(str(f))
    assert d.inv_no.iloc[0] == "00042" and pd.isna(d.inv_no.iloc[1]) and list(d.itc) == [180.0, 90.0]
    assert norm_invno(d.inv_no.iloc[0]) == norm_invno("42")


def test_component_assignment_equals_dense_on_real_candidate_graphs(monkeypatch):
    """Large months are solved per connected component (memory); on real candidate graphs this gives the same
    optimum and, without ties, the same pairs as the single dense solve used for every experiment."""
    import gstrecon.matchers as mt
    from gstrecon.experiment import _featurize
    from gstrecon.generate import make_cases
    tr = _featurize(make_cases("ct", 3, 93_500, "high"))
    sc = mt.PairScorer(seed=0).fit(pd.concat([f for *_, f in tr], ignore_index=True))
    for _, pr, b2b, f in _featurize(make_cases("cx", 4, 93_700, "high")):
        s = sc.predict(f)
        dense = mt.one_to_one(f, s, len(pr), len(b2b))
        monkeypatch.setattr(mt, "DENSE_LIMIT", 0)      # force the component path
        comp = mt.one_to_one(f, s, len(pr), len(b2b))
        monkeypatch.setattr(mt, "DENSE_LIMIT", 20_000_000)
        gain = lambda a: sum(np.log(max(x, 1e-6)) - np.log(0.02) for x in a[1][a[0] >= 0])  # noqa: E731
        assert gain(comp) == pytest.approx(gain(dense), abs=1e-9)
        assert np.array_equal(comp[0], dense[0]) and np.array_equal(comp[1], dense[1])  # 0 of 2,347 rows differed when checked
