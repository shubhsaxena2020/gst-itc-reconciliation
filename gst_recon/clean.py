"""Cleaning (study protocol, Part 4.1): GSTIN validation and single-character repair, invoice-number
normalisation and the trailing numeric serial.

GSTIN: uppercase, strip spaces, validate length 15, state code and check character. If invalid, try single-character
repair, kept only if the repaired GSTIN passes the checksum AND exists among the suppliers in GSTR-2B (and is unique).
Invoice number: uppercase, remove punctuation and spaces, strip financial-year tokens (2025-26, 25-26, 2025-2026),
strip a supplier prefix when consistent, strip leading zeros, extract the trailing numeric serial.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from gstrecon.gstin import STATE_CODES, correct_single_error, is_valid

_FY4 = re.compile(r"(?<!\d)20(\d{2})\s*[-/]\s*(?:20)?(\d{2})(?!\d)")
_FY2 = re.compile(r"(?<!\d)(\d{2})\s*[-/]\s*(\d{2})(?!\d)")


def gstin_ok(g: str) -> bool:
    return len(g) == 15 and g[:2] in STATE_CODES and is_valid(g)


def clean_gstins(typed: pd.Series, known: set[str]) -> pd.DataFrame:
    """typed: GSTINs as typed; known: valid supplier GSTINs present in GSTR-2B. Returns gstin_c, gstin_valid,
    gstin_repaired per row."""
    out_c, out_v, out_r = [], [], []
    cache = {}
    for g in typed.fillna("").astype(str):
        if g not in cache:
            c = re.sub(r"\s+", "", g).upper()
            if gstin_ok(c):
                cache[g] = (c, True, False)
            else:
                fix = sorted({x for x in correct_single_error(c) if gstin_ok(x) and x in known}) if len(c) == 15 else []
                cache[g] = (fix[0], False, True) if len(fix) == 1 else (c, False, False)
        c, v, r = cache[g]
        out_c.append(c); out_v.append(v); out_r.append(r)
    return pd.DataFrame(dict(gstin_c=out_c, gstin_valid=out_v, gstin_repaired=out_r), index=typed.index)


def _drop_fy(s: str) -> str:
    def r4(m):
        a, b = int(m.group(1)), int(m.group(2))
        return " " if b == (a + 1) % 100 else m.group(0)
    s = _FY4.sub(r4, s)
    return _FY2.sub(r4, s)


def norm_inv(s: str) -> str:
    s = _drop_fy(str(s).upper())
    s = re.sub(r"[^0-9A-Z]+", " ", s).strip()
    return "".join(t.lstrip("0") or "0" if t.isdigit() else t for t in s.split())


def serial(n: str) -> float:
    m = re.search(r"(\d+)$", n)
    return float(m.group(1)) if m else np.nan


def supplier_prefixes(norm: pd.Series, gstin: pd.Series, share: float = 0.8) -> dict[str, str]:
    """A supplier's prefix = leading letters shared by at least `share` of its (GSTR-2B) numbers."""
    out = {}
    for g, grp in norm.groupby(gstin):
        lead = [re.match(r"[A-Z]*", x).group(0) for x in grp]
        top, cnt = Counter(lead).most_common(1)[0]
        if top and cnt >= share * len(grp):
            out[g] = top
    return out


def prepare(books: pd.DataFrame, gstr2b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cleaned copies of both files with: gstin_c, gstin_valid, gstin_repaired, inv_n, serial, date, tax, head."""
    G = gstr2b.copy(); B = books.copy()
    gk = clean_gstins(G["gstin"], set())  # 2B GSTINs come from the portal: validated, not repaired
    G = pd.concat([G, gk], axis=1)
    known = set(G.loc[G.gstin_valid, "gstin_c"])
    B = pd.concat([B, clean_gstins(B["gstin"], known)], axis=1)
    for df in (B, G):
        df["inv_n"] = df["inv_no"].map(norm_inv)
        df["date"] = pd.to_datetime(df["inv_date"])
        df["tax"] = (df["igst"] + df["cgst"] + df["sgst"]).round(2)
        df["head"] = np.where(df["igst"].abs() > 0, "I", "CS")
    pref = supplier_prefixes(G["inv_n"], G["gstin_c"])
    for df in (B, G):
        df["inv_n"] = [x[len(pref[g]):] if g in pref and x.startswith(pref[g]) and len(x) > len(pref[g]) else x
                       for x, g in zip(df["inv_n"], df["gstin_c"])]
        df["serial"] = df["inv_n"].map(serial)
    return B.reset_index(drop=True), G.reset_index(drop=True)
