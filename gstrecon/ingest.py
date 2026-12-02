"""Read the files a firm actually has into the tool's ledger columns.

* GSTR-2B as downloaded from the GST portal:
  - JSON: `data.docdata.{b2b, b2ba, cdnr, cdnra}[]`. Each supplier has `ctin`, and its documents are in `inv[]`
    (invoices: `inum`, `dt`, `val`, `typ`; amendments also `oinum`, `oidt`) or `nt[]` (notes: `ntnum`, `typ` C/D,
    `suptyp`; amendments also `ontnum`, `ontdt`). Amounts are either per line in `items[]` (`num`, `rt`, `txval`,
    `igst`, `cgst`, `sgst`, `cess`) or, in newer files, as document totals (`txval`, `igst`, ... with no rate). Key names
    as used by GSTN's API payloads and the open-source India Compliance app (see NOTES.md, "Real-file formats").
  - Excel: one sheet per table (B2B, B2BA, B2B-CDNR, B2B-CDNRA), title rows, then a two-row header with merged group
    cells ("Invoice details", "Tax Amount"). The header row is found by its label ("GSTIN of supplier"), so a different
    number of title rows does not matter.
* Purchase registers exported from accounting software (Tally, Busy, ...) as CSV or Excel: report title rows above
  the header are skipped by finding the header row, Indian-style amounts ("1,23,456.00", "₹", "(500.00)") are parsed,
  and a small JSON mapping (`{"inv_no": "Bill No.", ...}`) can name the columns when auto-detection is not enough.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SECTIONS_2B = {"b2b": ("inv", "inum", "oinum"), "b2ba": ("inv", "inum", "oinum"),
               "cdnr": ("nt", "ntnum", "ontnum"), "cdnra": ("nt", "ntnum", "ontnum")}
SHEETS_2B = {"b2b": "b2b", "b2ba": "b2ba", "b2b_cdnr": "cdnr", "b2b_cdnra": "cdnra", "cdnr": "cdnr", "cdnra": "cdnra"}
LEDGER_COLS = ["supplier_gstin", "inv_no", "inv_date", "taxable", "igst", "cgst", "sgst", "rate", "doc_type"]


def norm_header(h) -> str:
    """'Taxable Value (₹)' -> 'taxable_value', 'State/UT Tax(₹)' -> 'state_ut_tax', 'GSTIN/UIN' -> 'gstin_uin'."""
    h = str(h).lower().replace("₹", " ").replace("(rs.)", " ").replace("(rs)", " ")
    return re.sub(r"[^a-z0-9]+", "_", h).strip("_")


def parse_amount(x) -> float:
    """1,23,456.78 / ₹ 1,000 / Rs 500 / INR 500 / 1,00,000/- / (500.00) / -12 / Nil / '' -> float (NaN when empty or
    unreadable; `unreadable_amounts` tells the two apart)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().replace("₹", "").replace(",", "").replace(" ", "").replace(" ", "")
    low = s.lower()
    if low in ("nil", "-", "--"):  # how Indian ledgers and the GST portal write zero
        return 0.0
    for prefix in ("rs.", "rs", "inr"):
        if low.startswith(prefix):
            s = s[len(prefix):]
            break
    if s.endswith("/-"):  # 1,00,000/- (Indian convention for a whole-rupee amount)
        s = s[:-2]
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return -v if neg else v


def amounts(s: pd.Series) -> pd.Series:
    """Always float64: an empty object column would otherwise stay object, which older pandas cannot round."""
    return (s.map(parse_amount) if s.dtype == object else pd.to_numeric(s, errors="coerce")).astype(float)


def unreadable_amounts(s: pd.Series) -> pd.Series:
    """True where a cell is not blank but is not a readable amount (for example '500 Dr'): such a value must not be
    silently read as 0."""
    blank = s.isna() | s.astype(str).str.strip().isin(["", "nan", "NaN", "None"])
    return ~blank & amounts(s.astype(object)).isna()


def doc_type_code(v) -> str:
    """Invoice / Credit Note / Debit Note in any spelling (or 2B's R, C, D) -> INV / CRN / DBN; '' if unknown."""
    t = norm_header(v)
    if t in ("c", "crn", "cr", "credit", "credit_note", "cdn_c") or t.startswith("credit"):
        return "CRN"
    if t in ("d", "dbn", "dr", "debit", "debit_note", "cdn_d") or t.startswith("debit"):
        return "DBN"
    if t in ("r", "inv", "invoice", "tax_invoice", "regular", "b2b", "purchase") or t.startswith("invoice"):
        return "INV"
    return ""


# ------------------------------------------------------------------ GSTR-2B JSON
def _doc_amounts(doc: dict) -> tuple[float, float, float, float, float | None]:
    items = doc.get("items") or []
    if items:
        tx = [float(it.get("txval", 0) or 0) for it in items]
        rate = float(items[int(np.argmax(np.abs(tx)))].get("rt", np.nan))  # the main line's rate if rates differ
        return (sum(tx), sum(float(it.get("igst", 0) or 0) for it in items), sum(float(it.get("cgst", 0) or 0) for it in items),
                sum(float(it.get("sgst", 0) or 0) for it in items), rate)
    return (float(doc.get("txval", 0) or 0), float(doc.get("igst", 0) or 0), float(doc.get("cgst", 0) or 0),
            float(doc.get("sgst", 0) or 0), None)


def gstr2b_rows_from_json(payload: dict) -> pd.DataFrame:
    data = payload.get("data", payload)
    docs = data.get("docdata", data)
    rows = []
    for sec, (key, numkey, origkey) in SECTIONS_2B.items():
        for sup in docs.get(sec) or []:
            for doc in sup.get(key) or []:
                tx, ig, cg, sg, rate = _doc_amounts(doc)
                dt = doc_type_code(doc.get("typ", "C")) if key == "nt" else "INV"
                sign = -1.0 if dt == "CRN" else 1.0  # the tool stores credit notes with negative amounts
                rows.append(dict(supplier_gstin=sup.get("ctin", ""), inv_no=str(doc.get(numkey, "")), inv_date=doc.get("dt", ""),
                                 taxable=sign * abs(tx), igst=sign * abs(ig), cgst=sign * abs(cg), sgst=sign * abs(sg),
                                 rate=np.nan if rate is None else rate, doc_type=dt, section=sec,
                                 orig_inv_no=str(doc.get(origkey, "") or ""), itc_available=doc.get("itcavl", ""),
                                 reverse_charge=doc.get("rev", "")))
    return apply_amendments(pd.DataFrame(rows, columns=LEDGER_COLS + ["section", "orig_inv_no", "itc_available", "reverse_charge"]))


def apply_amendments(df: pd.DataFrame) -> pd.DataFrame:
    """An amended document (B2BA / CDNRA) replaces its original when the original is in the same file; amendments of
    documents from earlier periods are kept as they are (with `orig_inv_no` for reference)."""
    if df.empty:
        return df.reset_index(drop=True)
    amended = df["section"].isin(["b2ba", "cdnra"])
    gone = set(zip(df.loc[amended, "supplier_gstin"], df.loc[amended, "orig_inv_no"]))
    drop = ~amended & pd.Series([(g, n) in gone for g, n in zip(df["supplier_gstin"], df["inv_no"])], index=df.index)
    return df[~drop].reset_index(drop=True)


def read_gstr2b_json(path) -> pd.DataFrame:
    return gstr2b_rows_from_json(json.loads(Path(path).read_text(encoding="utf-8-sig")))


# ------------------------------------------------------------------ Excel helpers
def _need_openpyxl():
    try:
        import openpyxl  # noqa: F401
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise SystemExit("reading Excel files needs openpyxl: pip install openpyxl (or save the sheet as CSV)") from e


def _header_frame(raw: pd.DataFrame, find, max_rows: int = 25) -> pd.DataFrame | None:
    """Locate the header row (first row where `find(normalised cells)` is true) and build column names; a second header
    row of sub-labels under merged group cells (e.g. 'Invoice details' over 'Invoice number') is merged in."""
    for r in range(min(max_rows, len(raw))):
        cells = [norm_header(x) if pd.notna(x) else "" for x in raw.iloc[r]]
        if not find(cells):
            continue
        names = pd.Series(cells).replace("", np.nan).ffill().fillna("").tolist()
        start = r + 1
        if start < len(raw):
            sub = [norm_header(x) if pd.notna(x) else "" for x in raw.iloc[start]]
            labelled = [s for s in sub if s]
            if labelled and all(re.search(r"[a-z]", s) and not re.fullmatch(r"\d{2}[a-z]{5}\d{4}[a-z0-9]{4}", s) for s in labelled):
                # sub-labels under an "... (Original)" group (amendment tables) keep that meaning: original_invoice_number
                names = [("original_" + s if "original" in n else s) if s else n for s, n in zip(sub, names)]
                start += 1
        body = raw.iloc[start:].copy()
        body.columns = _dedupe(names)
        body = body.dropna(how="all")
        return body[[c for c in body.columns if c]].reset_index(drop=True)
    return None


def _dedupe(names):
    seen, out = {}, []
    for n in names:
        k = seen.get(n, 0); seen[n] = k + 1
        out.append(n if k == 0 else f"{n}_{k}")
    return out


# ------------------------------------------------------------------ GSTR-2B Excel
TWO_B_COLS = {  # normalised Excel label -> ledger column (first match wins)
    "supplier_gstin": ["gstin_of_supplier"],
    "inv_no": ["invoice_number", "note_number", "invoice_no", "note_no"],
    "inv_date": ["invoice_date", "note_date"],
    "taxable": ["taxable_value"],
    "igst": ["integrated_tax"], "cgst": ["central_tax"], "sgst": ["state_ut_tax"],
    "rate": ["rate", "rate_percent", "applicable_of_tax_rate_rate"],
    "doc_type": ["note_type"],
    "orig_inv_no": ["original_invoice_number", "original_note_number", "invoice_number_original", "note_number_original"],
}


def is_gstr2b_excel(path) -> bool:
    _need_openpyxl()
    names = pd.ExcelFile(path).sheet_names
    return any(norm_header(n) in SHEETS_2B for n in names)


def read_gstr2b_excel(path) -> pd.DataFrame:
    _need_openpyxl()
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    rows = []
    for name, raw in sheets.items():
        sec = SHEETS_2B.get(norm_header(name))
        if sec is None:
            continue
        body = _header_frame(raw, lambda cells: "gstin_of_supplier" in cells)
        if body is None or body.empty:
            continue
        out = pd.DataFrame(index=body.index)
        for std, names in TWO_B_COLS.items():
            col = next((c for c in names if c in body.columns), None)
            out[std] = body[col] if col else (np.nan if std in ("rate",) else "")
        is_note = sec in ("cdnr", "cdnra")
        out["doc_type"] = [doc_type_code(v) or "CRN" for v in out["doc_type"]] if is_note else "INV"
        for c in ("taxable", "igst", "cgst", "sgst"):
            out[c] = amounts(out[c].astype(object))
        out["rate"] = amounts(out["rate"].astype(object))
        sign = np.where(out["doc_type"] == "CRN", -1.0, 1.0)
        for c in ("taxable", "igst", "cgst", "sgst"):
            out[c] = sign * out[c].abs()
        out["section"] = sec
        out["inv_no"] = out["inv_no"].astype(str)
        out["orig_inv_no"] = out["orig_inv_no"].fillna("").astype(str)
        rows.append(out[out["supplier_gstin"].notna() & (out["supplier_gstin"].astype(str).str.strip() != "")])
    if not rows:
        raise SystemExit(f"{path}: no GSTR-2B table (B2B, B2BA, B2B-CDNR, B2B-CDNRA) with a 'GSTIN of supplier' header")
    return apply_amendments(pd.concat(rows, ignore_index=True))


# ------------------------------------------------------------------ purchase registers (CSV / Excel)
def read_table(path, known_headers: set[str], mapping: dict | None = None) -> pd.DataFrame:
    """A register as text columns. The header is the first row (within the first 25) holding at least three known
    column names, or every name in `mapping`; title rows above it (company, period) are skipped."""
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        _need_openpyxl()
        raw = pd.read_excel(p, header=None, dtype=object)
    else:
        raw = pd.read_csv(p, header=None, dtype=str, keep_default_na=True, skip_blank_lines=False,
                          encoding="utf-8-sig", on_bad_lines="skip", engine="python")
    wanted = {norm_header(v) for v in (mapping or {}).values()}
    find = (lambda cells: wanted <= set(cells)) if wanted else (lambda cells: len(known_headers & set(cells)) >= 3)
    body = _header_frame(raw, find)
    if body is None and wanted:  # a mapped name is wrong: fall back to the usual detection so the caller can say which
        body = _header_frame(raw, lambda cells: len(known_headers & set(cells)) >= 3)
    if body is None:  # too few known names for a confident match: take the first row with any, so the
        body = _header_frame(raw, lambda cells: bool(known_headers & set(cells)))  # caller can name what is missing
    if body is None:
        raise SystemExit(f"{path}: could not find a header row (looked for column names such as GSTIN, invoice number, "
                         "date, taxable value); pass a column mapping")
    return body.astype(object).where(body.notna(), None)


def load_mapping(path_or_dict) -> dict | None:
    """{"supplier_gstin": "GSTIN/UIN", "inv_no": "Supplier Invoice No.", ...} from a JSON file or a dict."""
    if path_or_dict is None or isinstance(path_or_dict, dict):
        return path_or_dict
    m = json.loads(Path(path_or_dict).read_text(encoding="utf-8"))
    unknown = set(m) - set(LEDGER_COLS) - {"tax_amount"}
    if unknown:
        raise SystemExit(f"mapping {path_or_dict}: unknown target columns {sorted(unknown)}; use {LEDGER_COLS + ['tax_amount']}")
    return m
