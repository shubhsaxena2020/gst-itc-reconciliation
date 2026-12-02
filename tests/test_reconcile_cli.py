"""The user-facing reconcile tool end to end: run on a realistic month, certify on reviewed labels, train, the
command line, and every error exit. Uses a tiny real model (tests/test_core._stub_model) at a temporary path."""
import sys

import numpy as np
import pandas as pd
import pytest

import gstrecon.reconcile as rc
from gstrecon.generate import make_case, make_cases

USER_COLS = ["supplier_gstin", "inv_no", "inv_date", "doc_type", "rate", "taxable", "igst", "cgst", "sgst"]


@pytest.fixture()
def model(tmp_path, monkeypatch):
    from test_core import _stub_model
    path, th = _stub_model(tmp_path)
    monkeypatch.setattr(rc, "MODEL", path)
    return path, th


@pytest.fixture()
def month(tmp_path):
    """One generated month written as the user would supply it (portal-style headers for the 2B)."""
    c = make_case("u", 4711, "medium")
    pr, b2b = tmp_path / "pr.csv", tmp_path / "b2b.csv"
    c.pr[USER_COLS].to_csv(pr, index=False)
    c.b2b[USER_COLS].rename(columns={"supplier_gstin": "GSTIN of supplier", "inv_no": "Invoice number",
                                     "inv_date": "Invoice Date", "taxable": "Taxable Value (₹)", "igst": "Integrated Tax(₹)",
                                     "cgst": "Central Tax(₹)", "sgst": "State/UT Tax(₹)", "rate": "Rate (%)"}).to_csv(b2b, index=False)
    return c, str(pr), str(b2b)


def test_run_on_a_realistic_month_writes_a_complete_report(model, month, tmp_path, capsys):
    c, pr, b2b = month
    out = tmp_path / "rep.csv"
    rc.run(pr, b2b, str(out))
    rep = pd.read_csv(out, encoding="utf-8-sig")
    assert len(rep) == len(c.pr) and set(rep.decision) <= {"CLEAR", "REFER"} and (rep.decision == "CLEAR").any()
    assert rep.pr_row.sort_values().tolist() == list(range(len(c.pr)))
    cl = rep[rep.decision == "CLEAR"]
    assert cl.reason.str.startswith("Matched").all() and (cl.gstr2b_row >= 0).all()
    # cleared rows point at the right 2B entry far more often than not (tiny stub model, medium noise)
    truth = c.pr.true_2b.to_numpy()[cl.pr_row.to_numpy()]
    assert (cl.gstr2b_row.to_numpy() == truth).mean() > 0.95
    ref = rep[rep.decision == "REFER"].reason
    assert ref.str.startswith(("Not found", "No reliable match", "Proposed match")).all()
    assert ref.str.contains("differs|apart|not certified").any()  # 'Not found' is covered by the empty-2B test
    assert "CLEAR" in capsys.readouterr().out


def test_run_rejects_a_missing_model_and_an_uncertified_alpha(model, month, tmp_path, monkeypatch):
    _, pr, b2b = month
    with pytest.raises(SystemExit, match="not certified"):
        rc.run(pr, b2b, str(tmp_path / "r.csv"), alpha=0.002)
    monkeypatch.setattr(rc, "MODEL", tmp_path / "nowhere" / "m.joblib")
    with pytest.raises(SystemExit, match="no model"):
        rc.run(pr, b2b, str(tmp_path / "r.csv"))
    with pytest.raises(SystemExit, match="no model"):
        rc.certify(pr, b2b, str(tmp_path / "labels.csv"), 0.01)


def test_read_ledger_names_missing_required_columns(tmp_path):
    f = tmp_path / "x.csv"
    pd.DataFrame({"GSTIN": ["27AAPFU0939F1ZV"], "Taxable Value": [1]}).to_csv(f, index=False)
    with pytest.raises(SystemExit, match="inv_no"):
        rc.read_ledger(str(f))


def test_describe_gap_lists_each_difference():
    pr = pd.DataFrame({"taxable": [1000.0, 1000.0], "itc": [180.0, 180.0]})
    b2b = pd.DataFrame({"taxable": [900.0, 1000.0], "itc": [162.0, 120.0]})
    r = pd.Series(dict(rate_eq=0, date_diff=10, inv_norm_eq=0, inv_digits_eq=0, doc_eq=0, gstin_eq=0, gstin_fixed_eq=0))
    g = rc._describe_gap(pr, b2b, r, 0, 0)
    for part in ["taxable value differs by ₹100.00", "tax rate differs", "10 days apart", "invoice number differs",
                 "document type differs", "supplier GSTIN differs"]:
        assert part in g
    assert "tax amount differs by ₹60.00" in rc._describe_gap(pr, b2b, r, 1, 1)  # same value, different tax
    same = pd.Series(dict(rate_eq=1, date_diff=0, inv_norm_eq=1, inv_digits_eq=1, doc_eq=1, gstin_eq=1, gstin_fixed_eq=1))
    assert rc._describe_gap(pr, pr, same, 0, 0) == "small differences"


def test_certify_on_reviewed_labels_replaces_the_thresholds(model, month, tmp_path, capsys):
    import json
    c, pr, b2b = month
    lab = tmp_path / "labels.csv"
    pd.DataFrame({"pr_row": range(len(c.pr)), "gstr2b_row": c.pr.true_2b}).to_csv(lab, index=False)
    rc.certify(pr, b2b, str(lab), 0.05)
    M = rc.load_model(rc.MODEL)
    assert M["alpha"] == 0.05 and M["certified_on"].startswith("user data") and list(M["thresholds"]) == [0.05]
    th = json.loads(rc.thresholds_path(rc.MODEL).read_text())["thresholds"]
    assert list(th) == ["0.05"] and "re-certified" in capsys.readouterr().out
    # a target far too strict for one month cannot be certified, and the message says how much data it needs
    rc.certify(pr, b2b, str(lab), 0.0001)
    assert "NOT certifiable" in capsys.readouterr().out and not np.isfinite(rc.load_model(rc.MODEL)["layer"].lam)


def test_train_saves_a_consistent_model(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "MODEL", tmp_path / "models" / "recon_model.joblib")
    monkeypatch.setattr(rc, "make_cases", lambda p, n, s, noise: make_cases(p, min(n, 3), s, noise))  # small months
    rc.train(0.01, noise="low")
    M = rc.load_model(rc.MODEL)
    assert M["alpha"] == 0.01 and set(rc.TOOL_ALPHAS) <= set(M["thresholds"]) and M["thresholds"][0.01] == M["layer"].lam


def test_command_line_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(rc, "train", lambda *a: calls.append(("train", a)))
    monkeypatch.setattr(rc, "run", lambda *a, **k: calls.append(("run", a)))
    monkeypatch.setattr(rc, "certify", lambda *a, **k: calls.append(("certify", a)))
    for argv in (["train", "--alpha", "0.01"], ["run", "--pr", "p.csv", "--b2b", "b.csv", "--alpha", "0.005"],
                 ["certify", "--pr", "p.csv", "--b2b", "b.csv", "--labels", "l.csv"]):
        monkeypatch.setattr(sys, "argv", ["reconcile"] + argv)
        rc.main()
    assert calls == [("train", (0.01, "high")), ("run", ("p.csv", "b.csv", "reconciliation_report.csv", 0.005)),
                     ("certify", ("p.csv", "b.csv", "l.csv", 0.001))]
    monkeypatch.setattr(sys, "argv", ["reconcile"])
    with pytest.raises(SystemExit):
        rc.main()
