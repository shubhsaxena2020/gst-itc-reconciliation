"""Accountant-friendly Excel report (`reconcile run --xlsx report.xlsx`) and reading reviewer decisions back.

Sheets: Summary; CLEAR (each register entry next to its GSTR-2B partner); REVIEW (sorted by credit at stake, with
plain-English reason codes and a blank "Reviewer decision" column); UNMATCHED PR (entries with no GSTR-2B candidate) and
UNMATCHED 2B (GSTR-2B lines no entry was paired with: possibly credit not yet booked). Frozen header rows, filters and
readable widths; no macros.

Reviewer decisions (REVIEW and CLEAR sheets): "Match" = the proposed GSTR-2B line is right; "No match" = this entry
has no valid GSTR-2B line; or a number in "Correct GSTR-2B row" = the right line is that one. `reconcile certify
--labels report.xlsx` reads the rows with a decision and certifies on those rows only.
"""
from __future__ import annotations

import hashlib
import re
from copy import copy
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .normalize import norm_invno

DECISION_COL, CORRECT_COL = "Reviewer decision", "Correct GSTR-2B row"
YES = {"match", "yes", "y", "correct", "ok", "accept", "accepted", "match (correct)"}
NO = {"no match", "no", "n", "wrong", "reject", "rejected", "not matched", "none"}


# ------------------------------------------------------------------ reason codes
def _inv_difference(a: str, b: str) -> str | None:
    """Describe how two invoice numbers differ, in plain words (None if they agree once normalised)."""
    na, nb = norm_invno(a), norm_invno(b)

    def compact(s):  # letters and digits only, leading zeros dropped in every number: INV-03410 == INV03410
        return re.sub(r"\d+", lambda m: m.group(0).lstrip("0") or "0", re.sub(r"[^0-9A-Z]", "", str(s).upper()))
    if na == nb or compact(a) == compact(b):
        return None if str(a).strip() == str(b).strip() else f"invoice no. formatted differently ({a} vs {b})"
    if len(na) == len(nb):
        d = [k for k in range(len(na)) if na[k] != nb[k]]
        if len(d) == 2 and d[1] == d[0] + 1 and na[d[0]] == nb[d[1]] and na[d[1]] == nb[d[0]]:
            return f"invoice no. has two characters swapped ({a} vs {b})"
        look = str.maketrans("OILSBZ", "011582")
        if na.translate(look) == nb.translate(look):
            return f"invoice no. differs only in look-alike characters such as O/0, S/5 ({a} vs {b})"
        if len(d) == 1:
            return f"invoice no. differs by 1 {'digit' if na[d[0]].isdigit() and nb[d[0]].isdigit() else 'character'} ({a} vs {b})"
    return f"invoice no. differs ({a} vs {b})"


def sibling_index(b2b: pd.DataFrame) -> dict:
    """(supplier GSTIN, taxable value to the rupee) -> [(GSTR-2B row, invoice no.), ...] in file order."""
    idx: dict = {}
    for k, g, t, inv in zip(b2b.index, b2b.supplier_gstin.astype(str), b2b.taxable.round(0), b2b.inv_no):
        idx.setdefault((g, float(t)), []).append((k, inv))
    return idx


def reason_codes(pr_row: pd.Series, b_row: pd.Series | None, b2b: pd.DataFrame, partner: int,
                 confidence: float | None = None, threshold: float | None = None, sib_index: dict | None = None) -> list[str]:
    """Plain-English differences between a register entry and its proposed (or closest) GSTR-2B line."""
    if b_row is None:
        return ["not found in GSTR-2B: the supplier may not have reported it (yet)"]
    out = []
    g1, g2 = str(pr_row.supplier_gstin), str(b_row.supplier_gstin)
    if g1.strip() in ("", "None", "nan"):
        out.append(f"supplier GSTIN missing in the register (GSTR-2B: {g2}): never cleared; check the invoice")
    elif g1 != g2:
        from .normalize import gstin_variants
        out.append(f"supplier GSTIN has a typo, corrected by its check digit ({g1} vs {g2})" if g2 in gstin_variants(g1)
                   else f"supplier GSTIN differs ({g1} vs {g2})")
    inv = _inv_difference(pr_row.inv_no, b_row.inv_no)
    if inv:
        out.append(inv)
    dv = float(pr_row.taxable) - float(b_row.taxable)
    if abs(dv) >= 0.01:
        base = max(abs(float(b_row.taxable)), 1.0)
        out.append(f"taxable value differs by ₹{abs(dv):,.2f}" + (f" ({abs(dv) / base:.1%})" if abs(dv) / base >= 0.001 else "")
                   + (" (rounding)" if abs(dv) <= 1 else ""))
    dt = float(pr_row.itc) - float(b_row.itc)
    if abs(dt) >= 0.01 and abs(dv) < 0.01:
        out.append(f"tax amount differs by ₹{abs(dt):,.2f}")
    if int(pr_row.rate) != int(b_row.rate):
        out.append(f"rate {int(pr_row.rate)}% vs {int(b_row.rate)}%")
    d1, d2 = pd.Timestamp(pr_row.inv_date), pd.Timestamp(b_row.inv_date)
    if pd.isna(d1):
        out.append("invoice date missing in the register")
    elif pd.notna(d2) and d1 != d2:
        if d1.day <= 12 and d1.day == d2.month and d1.month == d2.day:
            out.append(f"day and month swapped ({d1:%d-%m-%Y} vs {d2:%d-%m-%Y})")
        else:
            n = abs((d1 - d2).days); out.append(f"date {n} day{'s' if n != 1 else ''} apart")
    if str(pr_row.doc_type) != str(b_row.doc_type):
        names = {"INV": "invoice", "CRN": "credit note", "DBN": "debit note"}
        out.append(f"document type differs ({names.get(pr_row.doc_type, pr_row.doc_type)} vs {names.get(b_row.doc_type, b_row.doc_type)})")
    key = (g2, float(round(float(b_row.taxable), 0)))
    if sib_index is None:  # one-off use; the report builds the index once (a scan per row made the report quadratic)
        sib_index = sibling_index(b2b)
    sibs = [str(x) for k, x in sib_index.get(key, []) if k != partner]
    if sibs:
        out.append(f"same-amount sibling exists in GSTR-2B ({', '.join(sibs[:3])}{' ...' if len(sibs) > 3 else ''})")
    if confidence is not None and threshold is not None and np.isfinite(threshold) and confidence < threshold:
        out.append(f"confidence {confidence:.5f} below the certified threshold {threshold:.5f}")
    return out or ["no difference found; below the certified threshold"]


# ------------------------------------------------------------------ workbook
def _sheet(wb, title: str, df: pd.DataFrame, money=(), dates=(), widths_cap: int = 60, editable=()):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    ws = wb.create_sheet(title)
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v) for v in row])
    bold = Font(bold=True); fill = PatternFill("solid", fgColor="DDEBF7"); edit = PatternFill("solid", fgColor="FFF2CC")
    for k, name in enumerate(df.columns, start=1):
        c = ws.cell(row=1, column=k); c.font = bold; c.fill = edit if name in editable else fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
        letter = get_column_letter(k)
        width = max([len(str(name))] + [len(str(v)) for v in df[name].head(500)]) + 2
        ws.column_dimensions[letter].width = min(max(width, 8), widths_cap)
        fmt = "#,##0.00" if name in money else ("dd-mm-yyyy" if name in dates else None)
        if (fmt or name in editable) and len(df):
            first = ws.cell(row=2, column=k)  # style one cell, then copy its style array down the column
            if fmt:
                first.number_format = fmt
            if name in editable:
                first.fill = edit
            for r in range(3, len(df) + 2):
                ws.cell(row=r, column=k)._style = copy(first._style)  # same as setting each cell, ~50x faster
    ws.freeze_panes = "B2"
    if len(df.columns):
        ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{max(len(df) + 1, 1)}"
    return ws


def _d(v):
    return v if isinstance(v, (date, datetime)) or v is None else pd.Timestamp(v).date() if pd.notna(v) else None


def write_report(path, pr: pd.DataFrame, b2b: pd.DataFrame, a: np.ndarray, p: np.ndarray, clear: np.ndarray,
                 closest: dict, threshold: float, meta: dict) -> Path:
    """Write the workbook. `a`: proposed GSTR-2B row per register row (-1 none); `p`: calibrated confidence;
    `clear`: decision; `closest`: register row -> closest GSTR-2B row for rows without a proposal."""
    try:
        from openpyxl import Workbook
    except ImportError as e:  # pragma: no cover
        raise SystemExit("--xlsx needs openpyxl: pip install openpyxl") from e
    n = len(pr); used = set(int(j) for j in a if j >= 0)
    sib = sibling_index(b2b)  # built once: looking siblings up per row made the report quadratic (scale benchmark)
    # plain row records, not a pandas Series per row (pr.iloc[i] was ~20% of the report's time on a 54k-row month)
    pr_rows, b_rows = list(pr.itertuples(index=False)), list(b2b.itertuples(index=False))
    review_rows, clear_rows, shown = [], [], set()
    row_no = pr.index.to_numpy()  # the register's own row numbers (the tool skips blank and total lines)
    for i in range(n):
        r = pr_rows[i]; j = int(a[i])
        side = dict(**{"PR row": int(row_no[i]), "Supplier GSTIN": r.supplier_gstin, "PR invoice no.": r.inv_no, "PR date": _d(r.inv_date),
                       "PR doc type": r.doc_type, "PR taxable": float(r.taxable), "PR rate %": int(r.rate), "PR ITC": float(r.itc)})
        k = j if j >= 0 else closest.get(i, -1)
        b = b_rows[k] if k >= 0 else None
        side.update({"GSTR-2B row": k if k >= 0 else None, "2B GSTIN": b.supplier_gstin if b is not None else "",
                     "2B invoice no.": b.inv_no if b is not None else "", "2B date": _d(b.inv_date) if b is not None else None,
                     "2B taxable": float(b.taxable) if b is not None else None, "2B rate %": int(b.rate) if b is not None else None,
                     "2B ITC": float(b.itc) if b is not None else None, "Confidence": round(float(p[i]), 5) if j >= 0 else None})
        if clear[i]:
            notes = [x for x in reason_codes(r, b, b2b, k, sib_index=sib) if not x.startswith("same-amount sibling")]
            side["Differences (benign)"] = "; ".join(notes) if notes and notes != ["no difference found; below the certified threshold"] else "exact"
            side[DECISION_COL] = None; side[CORRECT_COL] = None
            clear_rows.append(side); shown.add(i)
        elif j >= 0 or k >= 0:
            side["Status"] = "proposed match not certified" if j >= 0 else "no reliable match (closest line shown)"
            side["Reasons"] = "; ".join(reason_codes(r, b, b2b, k, float(p[i]) if j >= 0 else None, threshold, sib_index=sib))
            side[DECISION_COL] = None; side[CORRECT_COL] = None
            review_rows.append(side); shown.add(i)
    review = pd.DataFrame(review_rows)
    if len(review):  # priority: credit at stake first
        review = review.sort_values("PR ITC", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
        review.insert(0, "Priority", np.arange(1, len(review) + 1))
    un_pr = pr.iloc[[i for i in range(n) if i not in shown]]
    unmatched_pr = pd.DataFrame({"PR row": un_pr.index, "Supplier GSTIN": un_pr.supplier_gstin, "PR invoice no.": un_pr.inv_no,
                                 "PR date": [_d(x) for x in un_pr.inv_date], "PR taxable": un_pr.taxable, "PR ITC": un_pr.itc,
                                 "What it means": "not in GSTR-2B: credit cannot be taken yet; ask the supplier to report it"})
    un_b = b2b.iloc[[j for j in range(len(b2b)) if j not in used]]
    unmatched_2b = pd.DataFrame({"GSTR-2B row": un_b.index, "Supplier GSTIN": un_b.supplier_gstin, "2B invoice no.": un_b.inv_no,
                                 "2B date": [_d(x) for x in un_b.inv_date], "2B doc type": un_b.doc_type, "2B taxable": un_b.taxable,
                                 "2B ITC": un_b.itc, "What it means": "reported by the supplier but not paired with any register "
                                 "entry: not booked, booked differently, or not yours"})
    wb = Workbook(); ws = wb.active; ws.title = "Summary"
    itc_c = float(pr.itc[clear].abs().sum()) if n else 0.0
    rows = ([("WARNING", meta["warning"])] if meta.get("warning") else []) + [
            ("Run date", datetime.now().strftime("%d-%m-%Y %H:%M")), ("Purchase register file", meta.get("pr_file", "")),
            ("GSTR-2B file", meta.get("b2b_file", "")), ("Register entries", n), ("Cleared automatically", int(clear.sum())),
            ("Referred for review", len(review)), ("Register entries with no GSTR-2B candidate", len(unmatched_pr)),
            ("GSTR-2B lines not paired with any entry", len(unmatched_2b)),
            ("ITC cleared (₹)", round(itc_c, 2)), ("ITC in the register (₹)", round(float(pr.itc.abs().sum()), 2)),
            ("Certified target: share of cleared entries that may be wrong", f"{meta.get('alpha', float('nan')):g}"),
            ("Confidence threshold", round(float(threshold), 6) if np.isfinite(threshold) else "not certified (nothing cleared)"),
            ("Certified on", meta.get("certified_on", "")), ("Model", f"{meta.get('family', '')} ({meta.get('calibration', '')})"),
            ("Model file SHA-256 (first 16)", meta.get("model_sha", "")),
            ("How to review", "Fill 'Reviewer decision' on the REVIEW (and, for a sample, CLEAR) sheet: Match / No match, or put "
                              "the right line in 'Correct GSTR-2B row'. Then: python -m gstrecon.reconcile certify --pr ... --b2b ... "
                              "--labels this-file.xlsx"),
            ("Note", "Matching GSTR-2B is necessary, not sufficient: receipt, payment within 180 days and blocked credits "
                     "(s.17(5)) still apply.")]
    ws.append(["Item", "Value"])
    for r in rows:
        ws.append(list(r))
    from openpyxl.styles import Alignment, Font
    ws["A1"].font = Font(bold=True); ws["B1"].font = Font(bold=True)
    ws.column_dimensions["A"].width = 58; ws.column_dimensions["B"].width = 90
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    money = {"PR taxable", "PR ITC", "2B taxable", "2B ITC"}; dates = {"PR date", "2B date"}
    _sheet(wb, "CLEAR", pd.DataFrame(clear_rows), money, dates, editable=(DECISION_COL, CORRECT_COL))
    _sheet(wb, "REVIEW", review, money, dates, widths_cap=90, editable=(DECISION_COL, CORRECT_COL))
    _sheet(wb, "UNMATCHED PR", unmatched_pr, money, dates)
    _sheet(wb, "UNMATCHED 2B", unmatched_2b, money, dates)
    wb.save(path)
    return Path(path)


def add_sheet(path, title: str, df: pd.DataFrame, money=()) -> None:
    """Append a sheet (same styling as the report's own) to an existing workbook."""
    from openpyxl import load_workbook
    wb = load_workbook(path)
    _sheet(wb, title, df, money=set(money))
    wb.save(path)


def model_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------------ reviewer decisions -> certify labels
def _blank(v) -> bool:
    """An empty cell: None, NaN (how pandas reads a blank Excel cell) or only spaces."""
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == ""


def read_review_labels(path) -> pd.DataFrame:
    """Reviewed rows of the CLEAR and REVIEW sheets as labels (pr_row, gstr2b_row; -1 = no valid line).
    Rows without a decision are not labels and are left out."""
    sheets = pd.read_excel(path, sheet_name=None, dtype=object)
    out = []
    for name in ("CLEAR", "REVIEW"):
        df = sheets.get(name)
        if df is None or df.empty or DECISION_COL not in df:
            continue
        for _, r in df.iterrows():
            raw_dec, fix = r.get(DECISION_COL), r.get(CORRECT_COL)
            dec = "" if _blank(raw_dec) else str(raw_dec).strip().lower()
            has_fix = not _blank(fix)
            if not dec and not has_fix:
                continue
            if has_fix:
                lab = int(float(fix))
            elif dec in YES:
                g = r.get("GSTR-2B row")
                if g is None or (isinstance(g, float) and np.isnan(g)):
                    raise SystemExit(f"{path}: sheet {name}, PR row {r['PR row']}: 'Match' but there is no proposed GSTR-2B row; "
                                     f"put the right row in '{CORRECT_COL}' or write 'No match'")
                lab = int(float(g))
            elif dec in NO:
                lab = -1
            else:
                raise SystemExit(f"{path}: sheet {name}, PR row {r['PR row']}: unknown reviewer decision {r.get(DECISION_COL)!r}; "
                                 "use Match / No match, or a row number in 'Correct GSTR-2B row'")
            out.append((int(float(r["PR row"])), lab))
    lab = pd.DataFrame(out, columns=["pr_row", "gstr2b_row"]).drop_duplicates("pr_row", keep="last")
    if lab.empty:
        raise SystemExit(f"{path}: no reviewer decisions found (fill '{DECISION_COL}' on the REVIEW or CLEAR sheet)")
    return lab.sort_values("pr_row").reset_index(drop=True)
