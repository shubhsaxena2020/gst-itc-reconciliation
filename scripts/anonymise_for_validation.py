"""Prepare one month of a firm's reconciliation for the validation study. The FIRM runs this on its own computer.

  python scripts/anonymise_for_validation.py --month 2026-04 --pr "Purchase Register Apr.xlsx" --b2b GSTR2B_042026.json \
      --key-file firm_key.txt --out-dir validation_upload [--outcomes reconciliation_outcome.csv] [--mask-invoice-numbers]

Inputs are the files the firm already has, in the formats the tool reads (GSTR-2B portal JSON or Excel; purchase
register CSV/Excel from Tally, Busy or any software, title rows and Indian number formats allowed; `--pr-map` names
unusual columns). The firm's own reconciliation outcome comes either
  * from status columns in the register (found by name: 'Recon Status' / 'Match Status' / 'Status' and, optionally,
    'Matched 2B Invoice No.' and 'GSTIN as per 2B'; or name them with --status-col / --matched-inv-col /
    --matched-gstin-col), or
  * from a label file (--outcomes, CSV or Excel: pr_row, gstr2b_row with -1 for "no valid match"; rows as the tool's
    report numbers them), the same format as `python -m gstrecon.reconcile certify --labels`.
Without either, only automation (not errors) can be measured.

What is written to <out-dir>/<month>/ (and nothing else):
  anon_pr.csv, anon_b2b.csv   the tool's columns only: GSTIN (replaced), invoice number (kept, or masked), date, amounts,
                              rate, document type. Every other column (party names, narration, PAN, phone, ledger ...)
                              is dropped by an allow-list.
  outcomes.csv                pr_row, gstr2b_row, status (one of STATUSES), how it was resolved: row numbers only.
  anon_meta.json              counts, whether invoice numbers are masked, a fingerprint of the key (not the key).
  self_check.json             the privacy self-check (counts only).
GSTINs are replaced by keyed synthetic GSTINs (HMAC-SHA256 with the firm's secret key, which never leaves the firm):
the PAN inside is replaced too, state code, PAN holder type and shared-PAN groups are kept, and a one-character typo stays
the same typo, so the tool sees the same structure. The same key gives the same replacements every month.

The self-check runs before anything is written: it collects every raw identifier from the input files (GSTINs and PANs
anywhere in them, the buyer's own GSTIN, party / trade names, narration words, phone-like numbers, every value of every
dropped column) and refuses to write the month if any of them appears in any output file. Typical failure: invoice
numbers that contain a party name; rerun with --mask-invoice-numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gstrecon import ingest  # noqa: E402
from gstrecon.anonymise import build_mapping, mask_invoice  # noqa: E402
from gstrecon.gstin import correct_single_error  # noqa: E402
from gstrecon.normalize import norm_invno  # noqa: E402
from gstrecon.reconcile import COLUMN_SYNONYMS, entry_rows, read_ledger  # noqa: E402

TOOL = "validation-anonymiser"
KEEP = ["supplier_gstin", "inv_no", "inv_date", "taxable", "igst", "cgst", "sgst", "rate", "doc_type"]
KEEP_2B = KEEP + ["section", "orig_inv_no"]
STATUSES = ["matched", "mismatch", "not_in_2b", "duplicate", "unknown"]  # all but 'matched' mean "no valid match"
STATUS_WORDS = {  # normalised status text -> status; anything else must be named with --status-map
    "matched": ["matched", "match", "reconciled", "ok", "yes", "accepted", "exact_match", "fully_matched",
                "matched_with_tolerance", "auto_matched", "manually_matched", "matched_manually", "y"],
    "mismatch": ["mismatch", "mismatched", "partially_matched", "partial", "partial_match", "value_mismatch",
                 "amount_mismatch", "rate_mismatch", "tax_mismatch", "probable_match", "suggested_match", "no"],
    "not_in_2b": ["not_in_2b", "not_in_gstr_2b", "missing_in_2b", "missing_in_gstr_2b", "not_found", "unmatched",
                  "not_available", "missing", "only_in_pr", "only_in_books", "not_matched", "pending", "n"],
    "duplicate": ["duplicate", "duplicate_entry", "double_entry", "duplicate_in_books"],
    "unknown": ["", "nan", "none", "na", "n_a", "not_checked", "unreviewed"],
}
STATUS_COLS = ["recon_status", "reconciliation_status", "match_status", "matching_status", "status", "2b_status",
               "gstr_2b_status", "gstr2b_status", "itc_status"]
MATCHED_INV_COLS = ["matched_2b_invoice_no", "matched_2b_invoice_number", "2b_invoice_no", "2b_invoice_number",
                    "gstr_2b_invoice_no", "gstr2b_invoice_no", "matched_invoice_no", "invoice_no_as_per_2b",
                    "invoice_number_as_per_2b"]
MATCHED_GSTIN_COLS = ["gstin_as_per_2b", "matched_2b_gstin", "2b_gstin", "gstr_2b_gstin", "gstr2b_gstin"]
GSTIN_RE = re.compile(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]{3}")
PAN_RE = re.compile(r"[A-Z]{5}\d{4}[A-Z]")
LONG_DIGITS = re.compile(r"\d{8,}")
WORD = re.compile(r"[A-Z]{4,}")
COMMON = set("""BEING GOODS PURCHASED PURCHASE PURCHASES FROM VIDE BILL BILLS INVOICE INVOICES AGAINST TOTAL GRAND
SUB DATE PAID CASH BANK LEDGER ACCOUNT PRIVATE LIMITED TRADERS TRADING ENTERPRISES ENTERPRISE INDUSTRIES INDUSTRY COMPANY
CORPORATION AGENCIES AGENCY SONS INDIA INDIAN SALES SERVICES SERVICE SUPPLIER SUPPLIERS PARTY REGULAR CREDIT DEBIT NOTE
NOTES INPUT OUTPUT IGST CGST SGST UTGST CESS REVERSE CHARGE MATCHED MISMATCH PARTIALLY DUPLICATE PENDING UNKNOWN
VOUCHER TYPE NONE NULL WITH THAT THIS ENTRY ENTRIES BOOKED BOOKS PERIOD MONTH YEAR APRIL JUNE JULY AUGUST SEPTEMBER
OCTOBER NOVEMBER DECEMBER JANUARY FEBRUARY MARCH STOCK MATERIAL MATERIALS ITEMS ITEM FREIGHT CHARGES DISCOUNT ROUND
REMARKS NARRATION AMOUNT VALUE TAXABLE RATE GSTIN PURCHASE""".split())


# ------------------------------------------------------------------ reading
def key_bytes(path: str) -> tuple[bytes, bool]:
    kf = Path(path)
    created = not kf.exists()
    if created:
        kf.write_text(secrets.token_hex(32))
    return kf.read_text().strip().encode(), created


def fingerprint(key: bytes) -> str:
    """Identifies the key (so the study can check every month used the same one) without revealing it."""
    return hmac.new(key, b"gstrecon-validation-fingerprint", hashlib.sha256).hexdigest()[:12]


def _register_table(path, mapping):
    known = {ingest.norm_header(n) for names in COLUMN_SYNONYMS.values() for n in names}
    return ingest.read_table(Path(path), known, ingest.load_mapping(mapping))  # same rows as read_ledger


def _find(cols, given, names):
    if given:
        g = ingest.norm_header(given)
        if g not in cols:
            raise SystemExit(f"column {given!r} not found in the register; found {list(cols)}")
        return g
    return next((n for n in names if n in cols), None)


def _cell_text(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return str(v)


def raw_identifiers(paths, kept_values: set[str]) -> dict[str, set[str]]:
    """Every potential identifier in the raw input files, upper-case: GSTIN- and PAN-shaped strings anywhere, and the
    words (4+ letters, minus common accounting words) and long digit runs of every cell that the outputs do not carry."""
    cells = []
    for p in paths:
        p = Path(p); ext = p.suffix.lower()
        if ext == ".json":
            def walk(x):
                if isinstance(x, dict):
                    for v in x.values():
                        yield from walk(v)
                elif isinstance(x, list):
                    for v in x:
                        yield from walk(v)
                elif isinstance(x, str):
                    yield x
            cells += list(walk(json.loads(p.read_text(encoding="utf-8-sig"))))
        elif ext in (".xlsx", ".xlsm", ".xls"):
            for df in pd.read_excel(p, sheet_name=None, header=None, dtype=object).values():
                cells += [_cell_text(v) for v in df.to_numpy().ravel()]
        else:
            df = pd.read_csv(p, header=None, dtype=str, encoding="utf-8-sig", on_bad_lines="skip", engine="python")
            cells += [_cell_text(v) for v in df.to_numpy().ravel()]
    ids = dict(gstin=set(), pan=set(), word=set(), digits=set())
    for c in cells:
        u = c.upper().strip()
        if not u:
            continue
        for g in GSTIN_RE.findall(u.replace(" ", "")):
            ids["gstin"].add(g); ids["pan"].add(g[2:12])
        ids["pan"].update(PAN_RE.findall(u))
        if u in kept_values:  # a value the outputs legitimately carry (invoice number, document type, status, ...)
            continue
        ids["word"].update(w for w in WORD.findall(u) if w not in COMMON)
        ids["digits"].update(LONG_DIGITS.findall(u.replace(",", "")))
    kept_text = "\n".join(kept_values)  # a long invoice number quoted in a narration is not a phone number
    ids["digits"] = {d for d in ids["digits"] if d not in kept_text}
    return ids


COLUMNS = {"anon_pr.csv": KEEP, "anon_b2b.csv": KEEP_2B, "outcomes.csv": ["pr_row", "gstr2b_row", "status", "resolved_by"]}
VOCAB = {"doc_type": {"INV", "CRN", "DBN"}, "section": {"B2B", "B2BA", "CDNR", "CDNRA", ""},
         "status": {s.upper() for s in STATUSES}}
NUMERIC = {"taxable", "igst", "cgst", "sgst", "rate", "pr_row", "gstr2b_row", "inv_date"}


def self_check(out_files, ids: dict[str, set[str]], mapping: dict[str, str]) -> tuple[dict, list[str]]:
    """(counts for self_check.json, failures for the console). A failure names the file, column and kind of identifier
    but never the identifier, so the message can be shared. Columns this script fills from a closed vocabulary (document
    type, 2B section, status, how a label was resolved) are checked against that vocabulary; numbers and dates are kept
    by design; every other column is searched for every raw identifier."""
    fails, n_cells = [], 0
    for f in out_files:
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        extra = set(df.columns) - set(COLUMNS[Path(f).name])
        if extra:
            fails.append(f"{Path(f).name}: unexpected columns {sorted(extra)}")
        for col in df.columns:
            vals = df[col].str.upper().unique()
            n_cells += len(df)
            text = "\n".join(vals)
            for kind in ("gstin", "pan"):
                hit = sum(1 for s in ids[kind] if s in text)
                if hit:
                    fails.append(f"{Path(f).name}: column {col}: {hit} raw {kind.upper()}(s) found")
            if col in VOCAB:
                if set(vals) - VOCAB[col]:
                    fails.append(f"{Path(f).name}: column {col}: values outside its fixed vocabulary")
                continue
            if col == "resolved_by":
                if not all(re.fullmatch(r"[a-z_+]*", v) for v in df[col]):
                    fails.append(f"{Path(f).name}: column {col}: unexpected text")
                continue
            if col in NUMERIC:
                if not all(re.fullmatch(r"[-+0-9.eE]*|\d{4}-\d{2}-\d{2}|NAN|NAT", v) for v in vals):
                    fails.append(f"{Path(f).name}: column {col}: non-numeric text")
                continue
            hit = sum(1 for w in ids["word"] if w in text)
            if hit:
                fails.append(f"{Path(f).name}: column {col}: {hit} word(s) from names / narrations / dropped columns found")
            hit = sum(1 for d in ids["digits"] if d in text)
            if hit:
                fails.append(f"{Path(f).name}: column {col}: {hit} long number(s) from dropped columns (phone, account) found")
    same = sum(1 for a, b in mapping.items() if a == b)
    if same:
        fails.append(f"{same} GSTIN(s) mapped to themselves")
    counts = dict(passed=not fails, output_files=[Path(f).name for f in out_files], cells_checked=n_cells,
                  raw_gstins=len(ids["gstin"]), raw_pans=len(ids["pan"]), raw_words=len(ids["word"]),
                  raw_long_numbers=len(ids["digits"]), gstins_replaced=len(mapping), failures=len(fails))
    return counts, fails


# ------------------------------------------------------------------ the firm's outcome -> labels
def norm_status(v, extra: dict[str, str]) -> str:
    t = ingest.norm_header(_cell_text(v))
    if t in extra:
        return extra[t]
    for s, words in STATUS_WORDS.items():
        if t in words:
            return s
    raise ValueError(t)


def resolve_labels(pr: pd.DataFrame, b2b: pd.DataFrame, status, m_inv, m_gstin) -> pd.DataFrame:
    """The 2B row each 'matched' register row was matched to, found by (GSTIN, invoice number) as the firm wrote them.

    Order of attempts: the GSTIN given for the 2B side (or the register's own), then its single-character corrections,
    then the same PAN; the invoice number given for the 2B side (or the register's own) exactly, then normalised. Several
    2B rows qualifying (rare) -> the one with the nearest taxable value; none -> status 'unknown' (left out)."""
    g2b = b2b["supplier_gstin"].astype(str).str.strip().str.upper().to_numpy()
    inv_raw = b2b["inv_no"].astype(str).str.strip().str.upper().to_numpy()
    inv_n = np.array([norm_invno(x) for x in b2b["inv_no"].astype(str)])
    rows, how = [], []
    for i in range(len(pr)):
        if status[i] != "matched":
            rows.append(-1); how.append("status"); continue
        inv = _cell_text(m_inv[i]).strip() if m_inv is not None and _cell_text(m_inv[i]).strip() else _cell_text(pr.inv_no.iloc[i])
        g = (_cell_text(m_gstin[i]) if m_gstin is not None else "").strip().upper() or _cell_text(pr.supplier_gstin.iloc[i]).strip().upper()
        found, way = None, ""
        for label, gmask in (("gstin", g2b == g),
                             ("gstin_corrected", np.isin(g2b, correct_single_error(g)) if len(g) == 15 else np.zeros(len(g2b), bool)),
                             ("pan", (np.array([x[2:12] for x in g2b]) == g[2:12]) if len(g) == 15 else np.zeros(len(g2b), bool)),
                             ("invoice_only", np.ones(len(g2b), bool))):
            for ilabel, imask in (("exact", inv_raw == inv.upper()), ("normalised", inv_n == norm_invno(inv))):
                cand = np.flatnonzero(gmask & imask)
                if label == "invoice_only" and len(cand) != 1:
                    continue  # without a GSTIN, only a unique invoice number is trusted
                if len(cand):
                    found = int(cand[np.argmin(np.abs(b2b.taxable.to_numpy()[cand] - pr.taxable.iloc[i]))]) if len(cand) > 1 else int(cand[0])
                    way = f"{label}+{ilabel}" + ("+nearest_value" if len(cand) > 1 else "")
                    break
            if found is not None:
                break
        rows.append(-1 if found is None else found); how.append(way or "unresolved")
    st = np.array([("unknown" if h == "unresolved" else s) for s, h in zip(status, how)])
    return pd.DataFrame(dict(pr_row=np.arange(len(pr)), gstr2b_row=rows, status=st, resolved_by=how))


def outcome_from_file(path, n_pr: int, raw_rows: np.ndarray) -> pd.DataFrame:
    """Label file (pr_row, gstr2b_row) in the frame of the register as the tool reads it; mapped to the entry rows."""
    p = Path(path)
    lab = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xlsm", ".xls") else pd.read_csv(p)
    lab.columns = [ingest.norm_header(c) for c in lab.columns]
    if not {"pr_row", "gstr2b_row"} <= set(lab.columns):
        raise SystemExit(f"{path}: needs columns pr_row and gstr2b_row (-1 = no valid match); found {list(lab.columns)}")
    pos = {int(r): k for k, r in enumerate(raw_rows)}  # raw register row -> entry row
    out = pd.DataFrame(dict(pr_row=np.arange(n_pr), gstr2b_row=-1, status="unknown", resolved_by="not_listed"))
    for r, j in zip(lab.pr_row.astype(int), lab.gstr2b_row.astype(int)):
        if r in pos:
            out.loc[pos[r], ["gstr2b_row", "status", "resolved_by"]] = [j, "matched" if j >= 0 else "not_in_2b", "label_file"]
    return out


# ------------------------------------------------------------------ main
def prepare_month(month, pr_path, b2b_path, key_file, out_dir, outcomes=None, mask=False, pr_map=None, b2b_map=None,
                  status_col=None, matched_inv_col=None, matched_gstin_col=None, status_map=None) -> dict:
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise SystemExit("--month must look like 2026-04 (it becomes a folder name, so no client names)")
    key, created = key_bytes(key_file)
    pr_all = read_ledger(str(pr_path), pr_map)
    b2b = read_ledger(str(b2b_path), b2b_map)
    keep = entry_rows(pr_all)  # the tool's own rule: blank and total lines are not entries
    raw_rows = np.flatnonzero(keep)
    pr = pr_all[keep].reset_index(drop=True)

    extra = {ingest.norm_header(k): v for k, v in (json.loads(Path(status_map).read_text()) if status_map else {}).items()}
    bad = set(extra.values()) - set(STATUSES)
    if bad:
        raise SystemExit(f"--status-map: unknown statuses {sorted(bad)}; use {STATUSES}")
    if outcomes:
        lab = outcome_from_file(outcomes, len(pr), raw_rows)
    elif Path(pr_path).suffix.lower() != ".json":
        tab = _register_table(pr_path, pr_map)
        sc = _find(tab.columns, status_col, STATUS_COLS)
        if sc is None:
            lab = pd.DataFrame(dict(pr_row=np.arange(len(pr)), gstr2b_row=-1, status="unknown", resolved_by="no_outcome"))
        else:
            tab = tab.iloc[raw_rows].reset_index(drop=True)
            unknown = set()
            st = []
            for v in tab[sc]:
                try:
                    st.append(norm_status(v, extra))
                except ValueError as e:
                    unknown.add(str(e)); st.append("unknown")
            if unknown:
                raise SystemExit(f"status values not understood: {sorted(unknown)}. Write a JSON file mapping each to one of "
                                 f"{STATUSES} and pass --status-map")
            mi, mg = _find(tab.columns, matched_inv_col, MATCHED_INV_COLS), _find(tab.columns, matched_gstin_col, MATCHED_GSTIN_COLS)
            lab = resolve_labels(pr, b2b, np.array(st), tab[mi].to_numpy() if mi else None, tab[mg].to_numpy() if mg else None)
    else:
        lab = pd.DataFrame(dict(pr_row=np.arange(len(pr)), gstr2b_row=-1, status="unknown", resolved_by="no_outcome"))

    m = build_mapping(pr.supplier_gstin.tolist() + b2b.supplier_gstin.tolist(), key)
    tables = {}
    for tag, df, cols in (("pr", pr, KEEP), ("b2b", b2b, KEEP_2B)):
        df = df[[c for c in cols if c in df.columns]].copy()
        df["supplier_gstin"] = df["supplier_gstin"].map(lambda v: m.get(str(v).strip().upper(), "") if isinstance(v, str) else "")
        for c in ("inv_no", "orig_inv_no"):
            if c in df:
                df[c] = df[c].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
                if mask:
                    df[c] = df[c].map(lambda v: mask_invoice(v, key))
        tables[tag] = df

    kept_values = {str(v).upper().strip() for df in (pr_all, b2b) for c in ("inv_no", "orig_inv_no", "doc_type", "section")
                   if c in df for v in df[c].dropna()}
    if mask:  # masked invoice numbers are not carried: their raw words must not survive either
        kept_values -= {str(v).upper().strip() for df in (pr_all, b2b) for c in ("inv_no", "orig_inv_no") if c in df
                        for v in df[c].dropna()}
    ids = raw_identifiers([pr_path, b2b_path] + ([outcomes] if outcomes else []), kept_values)
    ids["gstin"] |= {str(g).strip().upper() for g in m}                       # typo'd GSTINs too
    ids["pan"] |= {str(g).strip().upper()[2:12] for g in m if len(str(g).strip()) == 15}

    tmp = Path(tempfile.mkdtemp(prefix="anon_check_"))
    try:
        files = []
        for tag, name in (("pr", "anon_pr.csv"), ("b2b", "anon_b2b.csv")):
            tables[tag].to_csv(tmp / name, index=False); files.append(tmp / name)
        lab.to_csv(tmp / "outcomes.csv", index=False); files.append(tmp / "outcomes.csv")
        counts, fails = self_check(files, ids, m)
        if fails:
            for f in fails:
                print("SELF-CHECK FAILED:", f)
            print("nothing was written. If invoice numbers carry names, rerun with --mask-invoice-numbers.")
            raise SystemExit(2)
        dest = Path(out_dir) / month
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy(f, dest / f.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    meta = dict(tool=TOOL, month=month, key_fingerprint=fingerprint(key), invoice_numbers_masked=bool(mask),
                pr_entries=int(len(pr)), pr_rows_dropped_as_not_entries=int((~keep).sum()), b2b_documents=int(len(b2b)),
                outcome_source=("label file" if outcomes else ("register columns" if lab.resolved_by.ne("no_outcome").any()
                                                                else "none")),
                outcome_status_counts={s: int((lab.status == s).sum()) for s in STATUSES},
                outcome_resolved_by=lab.resolved_by.value_counts().to_dict(),
                files=dict(pr="anon_pr.csv", b2b="anon_b2b.csv", outcomes="outcomes.csv"))
    (dest / "anon_meta.json").write_text(json.dumps(meta, indent=1))
    (dest / "self_check.json").write_text(json.dumps(counts, indent=1))
    if created:
        print(f"new key written to {key_file}: keep it private and use the same file for every month")
    print(f"{month}: {len(pr)} entries ({int((~keep).sum())} blank/total rows dropped), {len(b2b)} GSTR-2B documents; "
          f"outcome: {meta['outcome_status_counts']}; self-check passed ({counts['raw_gstins']} GSTINs, "
          f"{counts['raw_words']} name/narration words checked) -> {dest}")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--pr", required=True); ap.add_argument("--b2b", required=True)
    ap.add_argument("--key-file", required=True, help="secret key file; created if missing. Keep it; reuse it every month")
    ap.add_argument("--out-dir", default="validation_upload")
    ap.add_argument("--outcomes", default=None, help="label file (pr_row, gstr2b_row) instead of status columns")
    ap.add_argument("--mask-invoice-numbers", action="store_true")
    ap.add_argument("--pr-map", default=None); ap.add_argument("--b2b-map", default=None)
    ap.add_argument("--status-col", default=None); ap.add_argument("--matched-inv-col", default=None)
    ap.add_argument("--matched-gstin-col", default=None)
    ap.add_argument("--status-map", default=None, help='JSON {"their status text": "matched" | "mismatch" | ...}')
    a = ap.parse_args()
    prepare_month(a.month, a.pr, a.b2b, a.key_file, a.out_dir, a.outcomes, a.mask_invoice_numbers, a.pr_map, a.b2b_map,
                  a.status_col, a.matched_inv_col, a.matched_gstin_col, a.status_map)


if __name__ == "__main__":
    main()
