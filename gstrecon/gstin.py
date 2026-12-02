"""GSTIN helpers: structure, check digit, generation and fuzzy correction.

A GSTIN has 15 characters: 2-digit state code, 10-character PAN, 1 entity code,
the letter 'Z', and a check character. The check character is a Luhn-style
mod-36 checksum over the first 14 characters.
"""
from __future__ import annotations

import random
import re

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_VAL = {c: i for i, c in enumerate(CHARS)}

# A subset of real GST state codes (code -> name), enough for realistic variety.
STATE_CODES = {
    "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh", "10": "Bihar",
    "19": "West Bengal", "23": "Madhya Pradesh", "24": "Gujarat", "27": "Maharashtra",
    "29": "Karnataka", "32": "Kerala", "33": "Tamil Nadu", "36": "Telangana",
}

GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def check_char(first14: str) -> str:
    """Return the GSTIN check character for the first 14 characters."""
    total = 0
    for i, ch in enumerate(first14.upper()):
        factor = 1 if i % 2 == 0 else 2
        prod = _VAL[ch] * factor
        total += prod // 36 + prod % 36
    return CHARS[(36 - total % 36) % 36]


def _clean(gstin) -> str:
    return gstin.strip().upper() if isinstance(gstin, str) else ""


def is_valid(gstin: str) -> bool:
    g = _clean(gstin)
    if not GSTIN_RE.match(g):
        return False
    return check_char(g[:14]) == g[14]


def pan_of(gstin: str) -> str:
    g = _clean(gstin)
    return g[2:12] if len(g) >= 12 else ""


def random_pan(rng: random.Random, entity_letter: str = "C") -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    # 4th PAN character encodes holder type (C=company, F=firm, P=person ...)
    first3 = "".join(rng.choice(letters) for _ in range(3))
    fifth = rng.choice(letters)
    digits = "".join(rng.choice("0123456789") for _ in range(4))
    last = rng.choice(letters)
    return f"{first3}{entity_letter}{fifth}{digits}{last}"


def make_gstin(rng: random.Random, state: str, pan: str | None = None, entity: str = "1") -> str:
    pan = pan or random_pan(rng, rng.choice("CFPH"))
    first14 = f"{state}{pan}{entity}Z"
    return first14 + check_char(first14)


def correct_single_error(gstin: str) -> list[str]:
    """Return all valid GSTINs at Hamming distance 1 from an invalid one.

    Used by the normaliser: a single mistyped character usually breaks the
    checksum, and the set of one-edit valid neighbours is small.
    """
    g = _clean(gstin)
    if len(g) != 15 or is_valid(g):
        return []
    out = []
    for pos in range(15):
        for c in CHARS:
            if c == g[pos]:
                continue
            cand = g[:pos] + c + g[pos + 1:]
            if is_valid(cand):
                out.append(cand)
    return out
