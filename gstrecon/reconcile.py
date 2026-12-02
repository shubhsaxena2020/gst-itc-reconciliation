"""Reconciliation tool: purchase register CSV + GSTR-2B CSV -> report with CLEAR / REFER and reasons.

Train once (saves models/recon_model.joblib, a scorer + calibrator + certified threshold):
    python -m gstrecon.reconcile train --alpha 0.001
Reconcile:
    python -m gstrecon.reconcile run --pr purchase_register.csv --b2b gstr2b.csv --out report.csv

Accepted columns (case-insensitive; synonyms in COLUMN_SYNONYMS): supplier GSTIN, invoice number, invoice date,
taxable value, and either igst/cgst/sgst or a single tax amount; optional rate and document type.
The certified threshold carries its guarantee only for data that resemble the calibration data; re-certify on a
sample of your own reviewed reconciliations (command `certify`) before relying on it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .experiment import RiskLayer, _assign, _concat_pr, _featurize, _oof_assign
from . import ingest
from .features import build
from .generate import Case, make_cases
from .matchers import PairScorer, one_to_one
from . import why

# Header names (case and punctuation ignored), first match wins. The supplier's own invoice number and date come before
# generic ones, because accounting exports (Tally, Busy) also carry the buyer's voucher number and voucher date.
COLUMN_SYNONYMS = {
    "supplier_gstin": ["supplier_gstin", "gstin", "vendor_gstin", "gstin_of_supplier", "supplier gstin", "gstin_uin",
                       "party_gstin", "supplier_gstin_uin", "gstin_uin_of_supplier", "party_gstin_uin"],
    "inv_no": ["inv_no", "supplier_invoice_no", "supplier_invoice_number", "supplier_inv_no", "supplier_bill_no",
               "invoice_number", "invoice_no", "invoice number", "bill_no", "party_bill_no", "document_number", "doc_no",
               "note_number"],
    "inv_date": ["inv_date", "supplier_invoice_date", "supplier_inv_date", "supplier_bill_date", "invoice_date",
                 "invoice date", "bill_date", "party_bill_date", "document_date", "note_date", "date"],
    "taxable": ["taxable", "taxable_value", "taxable value", "taxable_amount", "taxable_amt", "assessable_value"],
    "igst": ["igst", "integrated_tax", "input_igst", "igst_amt", "igst_amount"],
    "cgst": ["cgst", "central_tax", "input_cgst", "cgst_amt", "cgst_amount"],
    "sgst": ["sgst", "state_tax", "utgst", "state_ut_tax", "sgst_utgst", "input_sgst", "sgst_amt", "sgst_amount",
             "input_sgst_utgst"],
    "tax_amount": ["tax_amount", "tax", "total_tax", "gst_amount", "gst_amt", "total_gst"],
    "rate": ["rate", "tax_rate", "gst_rate", "gst_rate_percent"], "doc_type": ["doc_type", "document_type", "type", "note_type"],
}
MODEL = Path("models/recon_model.joblib")
TOOL_ALPHAS = [0.01, 0.005, 0.001]


def thresholds_path(model_path: Path) -> Path:
    return Path(model_path).with_name("thresholds.json")


def load_model(path: Path | str = MODEL, alpha: float | None = None) -> dict:
    """Load the model and its thresholds file, check that they agree, and optionally switch to another certified alpha.

    Raises FileNotFoundError (missing model) or ValueError (inconsistent files, uncertified alpha)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no model at {path}: run `python -m gstrecon.reconcile train` or download the e2e kernel output")
    M = joblib.load(path)
    for k in ("scorer", "layer", "alpha"):
        if k not in M:
            raise ValueError(f"{path} is not a reconciliation model (missing '{k}')")
    tp = thresholds_path(path)
    th = {float(k): float(v) for k, v in json.loads(tp.read_text())["thresholds"].items()} if tp.exists() else {}
    if th and M["alpha"] in th and not (th[M["alpha"]] == M["layer"].lam or
                                        (np.isinf(th[M["alpha"]]) and np.isinf(M["layer"].lam))):
        raise ValueError(f"{tp} says {th[M['alpha']]} for alpha={M['alpha']} but the model holds {M['layer'].lam}")
    M["thresholds"] = th or {M["alpha"]: float(M["layer"].lam)}
    if alpha is not None and alpha != M["alpha"]:
        if alpha not in M["thresholds"]:
            raise ValueError(f"alpha={alpha} is not certified for this model; certified: {sorted(M['thresholds'])}")
        M["layer"].lam, M["alpha"] = M["thresholds"][alpha], alpha
    return M


def save_model(M: dict, path: Path | str = MODEL):
    """Write the model and a thresholds file that agrees with it."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    th = dict(M.get("thresholds", {})); th[M["alpha"]] = float(M["layer"].lam)
    M = dict(M, thresholds=th)
    joblib.dump(M, path)
    thresholds_path(path).write_text(json.dumps(dict(certified_on=M.get("certified_on"), delta=M.get("delta", 0.1),
                                                     family=M.get("family", "hgb"), calibration=M.get("calibration", "platt"),
                                                     thresholds={str(k): v for k, v in sorted(th.items())}), indent=1))


def _norm_header(h: str) -> str:
    """'Taxable Value (₹)' -> 'taxable_value', 'State/UT Tax(₹)' -> 'state_ut_tax', 'GSTIN of supplier' -> 'gstin_of_supplier'."""
    return ingest.norm_header(h)


def _parse_dates(s: pd.Series) -> pd.Series:
    """Each value by its own shape, so a file that mixes formats is read correctly: ISO (2026-04-07, also with a time,
    as Excel dates arrive) year first; dd-mm-yyyy, dd/mm/yy, dd.mm.yyyy (the Indian and GST-portal convention) day
    first; anything else (7-Apr-2026) as written. Unreadable or empty -> NaT."""
    txt = s.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = txt.str.extract(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:$|[ T])")
    dmy = txt.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})$")
    for (y, m, d), mask in (((iso[0], iso[1], iso[2]), iso[0].notna()), ((dmy[2], dmy[1], dmy[0]), dmy[0].notna())):
        if mask.any():
            yy = y[mask].where(y[mask].str.len() == 4, "20" + y[mask])
            out[mask] = pd.to_datetime(yy + "-" + m[mask].str.zfill(2) + "-" + d[mask].str.zfill(2), format="%Y-%m-%d",
                                       errors="coerce")
    rest = iso[0].isna() & dmy[0].isna() & ~txt.isin(["", "None", "nan", "NaN", "NaT", "<NA>"])
    if rest.any():
        out[rest] = pd.to_datetime(txt[rest], format="mixed", dayfirst=True, errors="coerce")
    return out.dt.date


def read_ledger(path: str, mapping=None) -> pd.DataFrame:
    """A purchase register or GSTR-2B in the tool's columns. Reads GSTR-2B JSON and Excel as downloaded from the GST
    portal, and registers as CSV or Excel (title rows above the header are skipped). `mapping` (a dict or a JSON file,
    {"inv_no": "Bill No.", ...}) names columns that the built-in header names do not cover."""
    p = Path(path); ext = p.suffix.lower()
    if ext == ".json":
        return _finish_ledger(ingest.read_gstr2b_json(p))
    if ext in (".xlsx", ".xlsm", ".xls") and mapping is None and ingest.is_gstr2b_excel(p):
        return _finish_ledger(ingest.read_gstr2b_excel(p))
    mapping = ingest.load_mapping(mapping)
    known = {_norm_header(n) for names in COLUMN_SYNONYMS.values() for n in names}
    raw = ingest.read_table(p, known, mapping)  # text: '00042' stays an invoice number, not the integer 42
    out = {}
    for std, col in (mapping or {}).items():
        if _norm_header(col) not in raw.columns:
            raise SystemExit(f"{path}: mapped column {col!r} for {std} not found; found {list(raw.columns)}")
        out[std] = raw[_norm_header(col)]
    for std, names in COLUMN_SYNONYMS.items():
        if std in out:
            continue
        for n in names:
            if _norm_header(n) in raw.columns:
                out[std] = raw[_norm_header(n)]; break
    missing = [c for c in ["supplier_gstin", "inv_no", "inv_date", "taxable"] if c not in out]
    if missing:
        raise SystemExit(f"{path}: missing required columns {missing}; found {list(raw.columns)}")
    return _finish_ledger(pd.DataFrame(out))


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "None", "nan", "NaN")


def entry_rows(df: pd.DataFrame) -> np.ndarray:
    """False for rows of a register that are not purchase entries: blank lines and (sub/grand) total rows, i.e. no
    supplier GSTIN and an empty invoice number or one that just says 'total'."""
    g = ~df["supplier_gstin"].map(_blank)
    inv = df["inv_no"].map(lambda v: "" if _blank(v) else str(v).strip())
    totals = (inv == "") | inv.str.lower().str.contains(r"\btotal\b")
    return (g | ~totals).to_numpy()


def has_gstin(df: pd.DataFrame) -> np.ndarray:
    """Rows that may be cleared at all: credit needs the supplier's GSTIN on the invoice, and the certificate never
    covered register entries without one."""
    return ~df["supplier_gstin"].map(_blank).to_numpy()


def _finish_ledger(df: pd.DataFrame) -> pd.DataFrame:
    """Amounts as numbers (Indian digit grouping, ₹, brackets for negatives), dates day-first when written dd-mm-yyyy,
    document types as INV / CRN / DBN with credit notes carrying negative amounts, ITC, rate and total."""
    df = df.copy()
    bad = pd.Series(False, index=df.index)  # a non-blank amount that cannot be read is flagged, never read as 0
    for c in ("taxable", "igst", "cgst", "sgst", "tax_amount"):
        if c in df:
            bad |= ingest.unreadable_amounts(df[c])
    if not {"igst", "cgst", "sgst"} & set(df.columns):
        tax = ingest.amounts(df.get("tax_amount", pd.Series(0.0, index=df.index)).astype(object)).fillna(0.0)
        df["igst"], df["cgst"], df["sgst"] = tax, 0.0, 0.0
    for c in ["igst", "cgst", "sgst"]:
        col = df[c] if c in df else pd.Series(0.0, index=df.index)
        df[c] = ingest.amounts(col.astype(object)).fillna(0.0)
    df["taxable"] = ingest.amounts(df["taxable"].astype(object)).fillna(0.0)
    df["inv_date"] = _parse_dates(df["inv_date"])
    given_doc = df["doc_type"].map(ingest.doc_type_code) if "doc_type" in df else pd.Series("", index=df.index)
    df["doc_type"] = np.where(given_doc != "", given_doc, np.where(df["taxable"] < 0, "CRN", "INV"))
    crn = (df["doc_type"] == "CRN").to_numpy()
    for c in ["taxable", "igst", "cgst", "sgst"]:
        df.loc[crn, c] = -df.loc[crn, c].abs()
    df["itc"] = (df["igst"] + df["cgst"] + df["sgst"]).round(2)
    implied = np.where(df["taxable"] != 0, (df["itc"] / df["taxable"].replace(0, np.nan) * 100).round(0), 0)
    given = (pd.to_numeric(df["rate"].astype(str).str.replace("%", "", regex=False).str.strip(), errors="coerce")
             if "rate" in df else pd.Series(np.nan, index=df.index))  # '18%', '18 %', 18
    df["rate"] = given.fillna(pd.Series(implied, index=df.index)).fillna(0).round(0).astype(int)
    df["total"] = (df["taxable"] + df["itc"]).round(2)
    df["supplier_gstin"] = df["supplier_gstin"].astype(object)
    df["amount_unreadable"] = bad.to_numpy()
    return df.drop(columns=[c for c in ["tax_amount"] if c in df]).reset_index(drop=True)


def train(alpha: float, noise: str = "high", seed: int = 0):
    tr = _featurize(make_cases("tr", 30, 950_000 + seed, noise)); ca = _featurize(make_cases("ca", 20, 950_300 + seed, noise))
    gr = _featurize(make_cases("gr", 10, 950_900 + seed, noise))  # unlabelled: threshold grid on the scorer's scale
    ftr = pd.concat([f for *_, f in tr], ignore_index=True)
    tr_pr, ca_pr, gr_pr = _concat_pr(tr), _concat_pr(ca), _concat_pr(gr)
    tr_a, tr_raw = _oof_assign(tr, seed)
    scorer = PairScorer(seed=seed).fit(ftr)
    ca_a, ca_raw = _assign(ca, scorer); gr_a, gr_raw = _assign(gr, scorer)
    layer = RiskLayer(tr_pr, tr_a, tr_raw).grid_from(gr_pr, gr_a, gr_raw)
    th = {a: float(layer.certify(ca_pr, ca_a, ca_raw, a)) for a in sorted(set(TOOL_ALPHAS) | {alpha}, reverse=True)}
    lam = layer.certify(ca_pr, ca_a, ca_raw, alpha)
    save_model(dict(scorer=scorer, layer=layer, alpha=alpha, delta=0.1, certified_on="synthetic generator", noise=noise,
                    thresholds=th), MODEL)
    print(f"saved {MODEL}: threshold {lam:.4f} certified for FCR <= {alpha:g} (delta 0.1) on synthetic calibration data")


def _describe_gap(pr, b2b, r, i, j):
    """What differs between PR row i and GSTR-2B row j (feature row r)."""
    parts = []
    dv = float(pr.loc[i, "taxable"] - b2b.loc[j, "taxable"])
    if abs(dv) > 1:
        parts.append(f"taxable value differs by ₹{dv:,.2f}")
    dt = float(pr.loc[i, "itc"] - b2b.loc[j, "itc"])
    if abs(dt) > 1 and abs(dv) <= 1:
        parts.append(f"tax amount differs by ₹{dt:,.2f}")
    if r.rate_eq == 0:
        parts.append("tax rate differs")
    if "inv_date" in pr and pd.isna(pr.loc[i, "inv_date"]):
        parts.append("invoice date missing in the register")
    elif r.date_diff > 3:
        parts.append(f"dates are {int(r.date_diff)} days apart")
    if r.inv_norm_eq == 0 and r.inv_digits_eq == 0:
        parts.append("invoice number differs")
    if r.doc_eq == 0:
        parts.append("document type differs (invoice vs credit/debit note)")
    if r.gstin_eq == 0 and r.gstin_fixed_eq == 0:
        parts.append("supplier GSTIN differs")
    return "; ".join(parts) or "small differences"


def _reasons(pr, b2b, feats, a, p, clear, pair_scores, threshold):
    """Plain-language reason for each decision."""
    f_idx = {(i, j): k for k, (i, j) in enumerate(zip(feats["i"], feats["j"]))}
    best = {}
    if len(feats):
        tmp = feats[["i", "j"]].assign(s=pair_scores).sort_values("s", ascending=False).drop_duplicates("i")
        best = dict(zip(tmp["i"], tmp["j"]))
    out = []
    for i in range(len(pr)):
        j = a[i]
        if clear[i]:
            notes = []
            k = f_idx.get((i, j))
            if k is not None:
                r = feats.iloc[k]
                if r.inv_raw_eq == 0:
                    notes.append("invoice number formatted differently")
                if r.gstin_eq == 0:
                    notes.append("GSTIN corrected by check digit")
                if 0 < np.expm1(r.taxable_absdiff_log) <= 1:
                    notes.append("rounding difference")
                if r.date_diff > 0:
                    notes.append(f"date differs by {int(r.date_diff)} day(s)")
            out.append("Matched" + (": " + "; ".join(notes) if notes else " exactly"))
            continue
        if j < 0:
            bj = best.get(i)
            if bj is None:
                out.append("Not found in GSTR-2B: no entry from this supplier/invoice - supplier may not have reported it")
            else:
                gap = _describe_gap(pr, b2b, feats.iloc[f_idx[(i, bj)]], i, bj)
                out.append(f"No reliable match; closest GSTR-2B entry {b2b.loc[bj, 'inv_no']}: {gap}")
            continue
        gap = _describe_gap(pr, b2b, feats.iloc[f_idx[(i, j)]], i, j)
        out.append(f"Proposed match {b2b.loc[j, 'inv_no']} not certified (confidence {p[i]:.5f} < threshold "
                   f"{threshold:.5f}); {gap}")
    return out


def masked_inputs(*paths) -> bool:
    """True if any input was written by the anonymiser with --mask-invoice-numbers (its anon_meta.json says so)."""
    from .anonymise import META_FILE
    for p in paths:
        m = Path(p).with_name(META_FILE)
        if m.exists():
            try:
                if json.loads(m.read_text()).get("invoice_numbers_masked"):
                    return True
            except (ValueError, AttributeError):  # damaged or not a JSON object: assume masked (the safe side)
                print(f"WARNING: {m} could not be read; treating the inputs as masked")
                return True
    return False


SUPPLIER_COLS = {"supplier_gstin": "Supplier GSTIN", "entries": "Entries", "cleared": "Cleared", "held": "Held for review",
                 "not_in_2b": "Not in GSTR-2B", "itc_total": "ITC in register", "itc_cleared": "ITC cleared",
                 "itc_at_stake": "ITC at stake (not cleared)"}
MASK_WARNING = "WARNING: certificate not validated on masked invoice numbers; re-certify on masked reviewed data before relying on CLEAR"
UNMASK_WARNING = "WARNING: the threshold was certified on masked invoice numbers; these inputs are not masked: re-certify"


def run(pr_path: str, b2b_path: str, out: str, alpha: float | None = None, pr_map=None, b2b_map=None, xlsx=None,
        strict_masked: bool = False):
    try:
        M = load_model(MODEL, alpha)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    pr_all, b2b = read_ledger(pr_path, pr_map), read_ledger(b2b_path, b2b_map)
    keep = entry_rows(pr_all)
    ids = np.flatnonzero(keep)  # report rows keep the register's own row numbers (0 = first data row)
    pr = pr_all[keep].reset_index(drop=True)
    if (~keep).any():
        print(f"{int((~keep).sum())} register rows with no supplier GSTIN and no invoice number (blank or total lines) "
              "were skipped")
    pr["true_2b"] = -1; pr["kind"] = "unknown"; pr["noise"] = ""; pr["counterpart"] = -1
    case = Case("user", "NA", (0, 0), pr, b2b)
    P, B, F = build(case, with_labels=False)
    sc = M["scorer"].predict(F) if len(F) else np.zeros(0)
    a, raw = one_to_one(F, sc, len(P), len(B))
    layer: RiskLayer = M["layer"]
    p = np.where(a >= 0, layer.prob(raw), 0.0)
    no_gstin = ~has_gstin(pr)
    bad_amount = pr["amount_unreadable"].to_numpy(bool) if "amount_unreadable" in pr else np.zeros(len(pr), bool)
    if bad_amount.any():
        print(f"{int(bad_amount.sum())} register entries have an amount that could not be read (register rows "
              f"{', '.join(map(str, ids[bad_amount][:10]))}{' ...' if bad_amount.sum() > 10 else ''}): they are referred, never cleared")
    if "amount_unreadable" in b2b and b2b["amount_unreadable"].any():
        print(f"{int(b2b['amount_unreadable'].sum())} GSTR-2B lines have an amount that could not be read")
    clear = layer.decide(P, a, raw) & ~no_gstin & ~bad_amount
    masked, cert_masked = masked_inputs(pr_path, b2b_path), bool(M.get("certified_on_masked", False))
    warning = MASK_WARNING if masked and not cert_masked else (UNMASK_WARNING if cert_masked and not masked else "")
    if warning:
        print(warning)
        if strict_masked and masked and not cert_masked:
            clear = np.zeros(len(P), dtype=bool)  # refuse to clear: everything is referred for review
            warning += " (--strict-masked: nothing was cleared)"
            print("--strict-masked: nothing cleared; every entry is referred for review")
    rep = pr[["supplier_gstin", "inv_no", "inv_date", "taxable", "itc"]].copy()
    rep.insert(0, "pr_row", ids)  # row of the input register (0 = first data row), as in certify labels
    rep["decision"] = np.where(clear, "CLEAR", "REFER")
    rep["gstr2b_row"] = np.where(a >= 0, a, -1)
    rep["gstr2b_inv_no"] = [b2b.loc[j, "inv_no"] if j >= 0 else "" for j in a]
    rep["gstr2b_taxable"] = [b2b.loc[j, "taxable"] if j >= 0 else np.nan for j in a]
    rep["confidence"] = np.round(p, 4)
    reasons = _reasons(P, B, F, a, p, clear, sc, float(layer.lam))
    rep["reason"] = [("Supplier GSTIN missing in the register: not cleared; check the supplier's invoice"
                      + (f" (proposed GSTR-2B entry {b2b.loc[j, 'inv_no']})" if j >= 0 else "")) if ng else
                     ("Amount could not be read in the register: not cleared; correct the amount and run again"
                      if ba else r)
                     for r, ng, ba, j in zip(reasons, no_gstin, bad_amount, a)]
    best = {}  # register row -> closest GSTR-2B line, for rows without a proposal (explanations and the workbook)
    if len(F):
        top = F[["i", "j"]].assign(s=sc).sort_values("s", ascending=False).drop_duplicates("i")
        best = dict(zip(top["i"].astype(int), top["j"].astype(int)))
    items = why.explain_all(pr, b2b, a, p, clear, best, float(layer.lam), no_gstin, bad_amount)
    rep["why"] = [why.render(x, "en") for x in items]
    rep["_items"] = items
    rep = rep.sort_values(["decision", "itc"], ascending=[False, False])
    rep.drop(columns="_items").to_csv(out, index=False, encoding="utf-8-sig")
    n = len(rep); c = int(clear.sum())
    print(f"{n} purchase-register entries: {c} CLEAR ({c / max(n, 1):.1%}), {n - c} REFER; ITC cleared "
          f"₹{rep.loc[rep.decision == 'CLEAR', 'itc'].abs().sum():,.2f} of ₹{rep['itc'].abs().sum():,.2f}")
    print(f"threshold certified for false-clearance rate <= {M['alpha']:g} on {M['certified_on']}; re-certify on your own reviewed data")
    print("report:", out)
    sup = why.supplier_summary(rep.assign(status=[why.status_of(x) for x in rep["_items"]]))
    if xlsx:
        from .xlsx_report import add_sheet, model_sha, write_report
        meta = dict(pr_file=Path(pr_path).name, b2b_file=Path(b2b_path).name, alpha=M["alpha"],
                    certified_on=M.get("certified_on", ""), family=M.get("family", "hgb"),
                    calibration=M.get("calibration", "platt"), model_sha=model_sha(MODEL), warning=warning)
        write_report(xlsx, pr.set_axis(ids), b2b, a, p, clear, best, float(layer.lam), meta)  # register row numbers
        add_sheet(xlsx, "BY SUPPLIER", sup.rename(columns=SUPPLIER_COLS), money=("ITC in register", "ITC cleared",
                                                                                "ITC at stake (not cleared)"))
        print("Excel report:", xlsx)
    return dict(report=rep, suppliers=sup, alpha=M["alpha"], level=float(layer.lam),
                certified_on=M.get("certified_on", ""), warning=warning, b2b=b2b)


def certify(pr_path: str, b2b_path: str, labels_path: str, alpha: float, pr_map=None, b2b_map=None):
    """Re-certify the threshold on the user's own reviewed reconciliation. Labels: a CSV (pr_row, gstr2b_row or -1; rows
    not listed count as 'no valid line'), or the Excel report with 'Reviewer decision' filled in, in which case only the
    reviewed rows are used."""
    try:
        M = load_model(MODEL)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    pr_all, b2b = read_ledger(pr_path, pr_map), read_ledger(b2b_path, b2b_map)
    reviewed_only = Path(labels_path).suffix.lower() in (".xlsx", ".xlsm")
    if reviewed_only:
        from .xlsx_report import read_review_labels
        lab = read_review_labels(labels_path)
    else:
        lab = pd.read_csv(labels_path)
    pr_all["true_2b"] = lab.set_index("pr_row")["gstr2b_row"].reindex(range(len(pr_all))).fillna(-1).astype(int).values
    keep = entry_rows(pr_all)  # labels use the register's own row numbers, as the report does; blank/total rows drop out
    pos = {int(r): k for k, r in enumerate(np.flatnonzero(keep))}
    pr = pr_all[keep].reset_index(drop=True)
    pr["kind"] = np.where(pr["true_2b"] >= 0, "match", "unknown"); pr["noise"] = ""; pr["counterpart"] = -1
    P, B, F = build(Case("user", "NA", (0, 0), pr, b2b))
    a, raw = one_to_one(F, M["scorer"].predict(F), len(P), len(B))
    rows = (np.array([pos[int(r)] for r in lab["pr_row"] if int(r) in pos], dtype=int) if reviewed_only
            else np.arange(len(P)))
    lam = M["layer"].certify(P.assign(case="user").iloc[rows].reset_index(drop=True), a[rows], raw[rows], alpha)
    digest = hashlib.sha256(Path(labels_path).read_bytes()).hexdigest()[:12]  # not the path: it may name the client
    M["alpha"], M["certified_on"] = alpha, f"user data ({len(rows)} reviewed rows, labels sha256 {digest})"
    M["thresholds"] = {alpha: float(lam)}  # thresholds certified on other data no longer apply
    M["certified_on_masked"] = masked_inputs(pr_path, b2b_path)  # a masked certificate covers masked inputs only
    save_model(M, MODEL)
    print(f"re-certified: threshold {lam:.4f} for FCR <= {alpha:g}" + ("" if np.isfinite(lam) else
          f" - NOT certifiable with {len(rows)} rows; need about {2.3 / alpha:,.0f} reviewed clearances")
          + (f" ({len(rows)} reviewed rows used)" if reviewed_only else ""))


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    for stream in (sys.stdout, sys.stderr):  # a Windows console (cp1252) cannot print the rupee sign: replace, do not crash
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--alpha", type=float, default=0.001); t.add_argument("--noise", default="high")
    r = sub.add_parser("run"); r.add_argument("--pr", required=True); r.add_argument("--b2b", required=True); r.add_argument("--out", default="reconciliation_report.csv")
    r.add_argument("--alpha", type=float, default=None, help="use another certified target from the thresholds file")
    c = sub.add_parser("certify"); c.add_argument("--pr", required=True); c.add_argument("--b2b", required=True)
    c.add_argument("--labels", required=True); c.add_argument("--alpha", type=float, default=0.001)
    r.add_argument("--xlsx", default=None, help="also write an Excel report for the accountant (Summary, CLEAR, REVIEW, UNMATCHED)")
    r.add_argument("--strict-masked", action="store_true",
                   help="refuse to clear inputs with masked invoice numbers unless the model was certified on masked reviewed data")
    for sp in (r, c):
        sp.add_argument("--pr-map", default=None, help="JSON file naming the register's columns, e.g. {\"inv_no\": \"Bill No.\"}")
        sp.add_argument("--b2b-map", default=None, help="the same for a GSTR-2B CSV with unusual headers")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.alpha, a.noise)
    elif a.cmd == "run":
        run(a.pr, a.b2b, a.out, a.alpha, pr_map=a.pr_map, b2b_map=a.b2b_map, xlsx=a.xlsx, strict_masked=a.strict_masked)
    else:
        certify(a.pr, a.b2b, a.labels, a.alpha, pr_map=a.pr_map, b2b_map=a.b2b_map)


if __name__ == "__main__":
    main()
