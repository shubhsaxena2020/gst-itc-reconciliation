"""Layer 1: cleaning and normalisation of invoice numbers, GSTINs, dates and amounts."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import pandas as pd

from .gstin import correct_single_error, is_valid

_FY = re.compile(r"20(\d{2})\s*[-/]?\s*(?:20)?(\d{2})(?!\d)")
_CONF = str.maketrans({"O": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2"})


def _text(s) -> str:
    """Upper-case text with copy-paste artefacts removed: NFKC (full-width forms), zero-width/format characters
    dropped, any Unicode decimal digit (e.g. Devanagari) mapped to ASCII. Missing values become ''."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s)
    if s.isascii():
        return s.upper()
    return "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in s
                   if unicodedata.category(ch) != "Cf").upper()


def _drop_fy(s: str) -> str:
    def repl(m: re.Match) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        return " " if b == (a + 1) % 100 else m.group(0)
    return _FY.sub(repl, s)


@lru_cache(maxsize=200_000)
def norm_invno(s: str) -> str:
    """Canonical invoice number: upper case, no fiscal-year token, no separators,
    leading zeros removed from each numeric run."""
    s = _text(s).replace("#", " ")
    s = _drop_fy(s)
    s = re.sub(r"[^0-9A-Z]+", " ", s).strip()
    toks = [t.lstrip("0") or "0" if t.isdigit() else t for t in s.split()]
    return "".join(toks)


@lru_cache(maxsize=200_000)
def digits_key(s: str) -> str:
    """Numeric core after fiscal-year removal, with look-alike letters mapped to
    digits when they sit next to digits (O->0, I->1, S->5, B->8 ...)."""
    s = _drop_fy(_text(s))
    chars = list(s)
    for i, ch in enumerate(chars):
        if ch in "OILSBZ":
            nb = (chars[i - 1] if i else "") + (chars[i + 1] if i + 1 < len(chars) else "")
            if any(c.isdigit() for c in nb):
                chars[i] = ch.translate(_CONF)
    runs = re.findall(r"\d+", "".join(chars))
    return (max(runs, key=len).lstrip("0") or "0") if runs else ""


@lru_cache(maxsize=50_000)
def gstin_variants(g: str) -> tuple[str, ...]:
    """The GSTIN itself, plus its valid single-edit corrections when it fails the checksum."""
    g = g.strip().upper() if isinstance(g, str) else ""
    if is_valid(g):
        return (g,)
    return (g,) + tuple(correct_single_error(g))


def _text_col(s: pd.Series) -> pd.Series:
    """Column as text, blank cells (NaN/None, also in an all-blank float column) as ''."""
    return s.astype(object).where(s.notna(), "").astype(str)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["supplier_gstin"] = _text_col(out["supplier_gstin"]).str.strip().str.upper()
    out["gstin_ok"] = out["supplier_gstin"].map(is_valid)
    out["pan"] = out["supplier_gstin"].str[2:12]
    out["inv_raw"] = _text_col(out["inv_no"])
    out["inv_norm"] = out["inv_raw"].map(norm_invno)
    out["inv_digits"] = out["inv_raw"].map(digits_key)
    out["inv_date"] = pd.to_datetime(out["inv_date"])
    out["tax_type"] = (out["igst"].abs() > 0).astype(int)
    return out
