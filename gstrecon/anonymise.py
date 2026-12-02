"""Anonymise a purchase register and GSTR-2B (CSV) before sharing them for validation.

Every supplier GSTIN is replaced by a synthetic GSTIN that is still valid, keeps its state code, entity
code and PAN holder type, and keeps which registrations share a PAN. An invalid (mistyped) GSTIN that is
one character away from a GSTIN in the files becomes the same typo of that GSTIN's replacement, so the
data-entry noise the method relies on survives. Columns holding names (trade, legal, vendor, supplier
name) are dropped. Invoice numbers, dates and amounts are kept, since matching needs them; check that
invoice numbers do not contain names before sharing.

The mapping is a keyed hash: the same key gives the same synthetic GSTINs, so several months anonymised
with one key stay linkable; without the key the mapping cannot be reversed. Keep the key private.

Inputs may be plain CSVs (their own columns are kept), GSTR-2B as downloaded from the portal (JSON or Excel), or
purchase-register exports (CSV/Excel, e.g. Tally or Busy); the latter are written in the tool's standard columns.

Usage: python -m gstrecon.anonymise --pr pr.csv --b2b gstr2b.csv --out-dir anon/ [--key-file key.txt]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import hmac
import random
import secrets
from pathlib import Path

import pandas as pd

from .gstin import check_char, correct_single_error, is_valid
from .reconcile import COLUMN_SYNONYMS, _norm_header

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
META_FILE = "anon_meta.json"
DIGITS = "0123456789"


def _gstin_column(df: pd.DataFrame) -> str:
    wanted = {_norm_header(n) for n in COLUMN_SYNONYMS["supplier_gstin"]}
    for c in df.columns:
        if _norm_header(c) in wanted:
            return c
    raise SystemExit(f"no supplier-GSTIN column found among {list(df.columns)}")


def _name_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "name" in _norm_header(c).split("_")]


def _unrecognised_columns(df: pd.DataFrame) -> list[str]:
    """Columns the tool does not use (party names under other headers such as 'Particulars', narrations, remarks,
    ledger names, ...). Only recognised columns are kept: an allow-list, so an unexpected header cannot leak a name."""
    known = {_norm_header(n) for names in COLUMN_SYNONYMS.values() for n in names}
    return [c for c in df.columns if _norm_header(c) not in known]


# --- optional keyed masking of invoice numbers -------------------------------------------------------------------
# A keyed character map, the same for both files, that is a bijection AND respects the tool's look-alike classes
# (normalize._CONF: 0/O, 1/I/L, 2/Z, 5/S, 8/B). So two invoice numbers are equal after masking exactly when they were
# equal before, and look-alike-equal (e.g. A32S5 vs A3255) exactly when they were before: no look-alike link is lost
# and none is created. Construction:
#   - 0/O and 1/I/L are kept (0 keeps leading zeros; {1, I, L} is the only class with two letters, so it can only map
#     to itself);
#   - the digits 2, 5, 8 are permuted among themselves by the key, and Z, S, B follow their digit (5 -> 8 means S -> B);
#   - the other digits (3, 4, 6, 7, 9) and the letters outside the look-alike classes are deranged by the key;
#   - separators and fiscal-year tokens (2025-26: the spans normalize._drop_fy removes) are kept; case is kept.
# (Until 28 Nov 2026 the look-alike letters were kept while their digits moved, which could create a false look-alike
# link, e.g. '#A32S5' vs the masked sibling of 'A3245'; found by the hgb50-tool checks, NOTES.md.)
_KEEP_CHARS = set("01OIL")
_CLASS_LETTER = {"2": "Z", "5": "S", "8": "B"}                     # look-alike classes with one digit and one letter
_CLASS_DIGIT = {v: k for k, v in _CLASS_LETTER.items()}
_FREE_LETTERS = "".join(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in _KEEP_CHARS and c not in _CLASS_DIGIT)
_FREE_DIGITS = "34679"


def _derangement(alphabet: str, key: bytes) -> dict[str, str]:
    seed = int.from_bytes(hmac.new(key, ("perm:" + alphabet).encode(), hashlib.sha256).digest()[:8], "big")
    order = list(alphabet); random.Random(seed).shuffle(order)
    return {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}  # a cycle: no character maps to itself


def _char_map(key: bytes) -> dict[str, str]:
    """The masking map on upper-case letters and digits (characters not in it are kept)."""
    m = {c: c for c in _KEEP_CHARS}
    m.update(_derangement(_FREE_LETTERS, key)); m.update(_derangement(_FREE_DIGITS, key))
    cd = _derangement("".join(_CLASS_LETTER), key)
    m.update(cd)
    m.update({_CLASS_LETTER[d]: _CLASS_LETTER[e] for d, e in cd.items()})
    return m


def mask_invoice(value, key: bytes):
    if not isinstance(value, str) or not value:
        return value
    from .normalize import _FY
    cm = _char_map(key)
    keep = [False] * len(value)
    for m in _FY.finditer(value.upper()):
        if int(m.group(2)) == (int(m.group(1)) + 1) % 100:  # exactly the fiscal-year tokens the normaliser drops
            for k in range(m.start(), m.end()):
                keep[k] = True
    out = []
    for k, ch in enumerate(value):
        up = ch.upper()
        if keep[k] or up not in cm:
            out.append(ch)
        else:
            out.append(cm[up] if ch == up else cm[up].lower())
    return "".join(out)


def _invoice_columns(df: pd.DataFrame) -> list[str]:
    wanted = {_norm_header(n) for n in COLUMN_SYNONYMS["inv_no"]} | {"orig_inv_no"}
    return [c for c in df.columns if _norm_header(c) in wanted]


def _synthetic_pan(pan: str, key: bytes) -> str:
    """Keyed, deterministic PAN of the same shape; keeps the 4th character (holder type: C, F, P, H ...)."""
    h = hmac.new(key, pan.encode(), hashlib.sha256).digest()
    pick = lambda alphabet, k: alphabet[h[k] % len(alphabet)]  # noqa: E731
    return (pick(LETTERS, 0) + pick(LETTERS, 1) + pick(LETTERS, 2) + pan[3] + pick(LETTERS, 3)
            + "".join(pick(DIGITS, 4 + i) for i in range(4)) + pick(LETTERS, 8))


def _map_valid(g: str, key: bytes) -> str:
    first14 = g[:2] + _synthetic_pan(g[2:12], key) + g[12:14]
    return first14 + check_char(first14)


def build_mapping(values: list[str], key: bytes) -> dict[str, str]:
    vals = sorted({str(v).strip().upper() for v in values if isinstance(v, str) and v.strip()})
    valid = {v for v in vals if is_valid(v)}
    m = {v: _map_valid(v, key) for v in valid}
    for v in vals:
        if v in m:
            continue
        near = [c for c in correct_single_error(v) if c in valid]
        if near:  # same typo, applied to the replacement
            c = near[0]; pos = next(i for i in range(15) if v[i] != c[i]); r = m[c]
            m[v] = r[:pos] + v[pos] + r[pos + 1:]
        elif len(v) == 15:  # invalid and not near a file GSTIN: same structure, PAN replaced, still invalid
            f14 = v[:2] + _synthetic_pan(v[2:12], key) + v[12:14]
            last = v[14]
            while is_valid(f14 + last):
                last = DIGITS[(DIGITS.index(last) + 1) % 10] if last in DIGITS else "0"
            m[v] = f14 + last
        else:     # not GSTIN-shaped: opaque token of the same length
            m[v] = hmac.new(key, v.encode(), hashlib.sha256).hexdigest().upper()[: max(len(v), 1)]
    return m


def _load(path: str, mapping=None) -> tuple[pd.DataFrame, str]:
    """(table, GSTIN column). A plain CSV keeps its own recognised columns; anything else (portal JSON or Excel,
    accounting exports with title rows, or a CSV that needs a column mapping) is read by the reconcile tool and written
    in the tool's standard columns, which carry no names."""
    p = Path(path)
    if p.suffix.lower() == ".csv" and mapping is None:
        df = pd.read_csv(p, dtype=str)
        try:
            return df, _gstin_column(df)
        except SystemExit:
            pass  # e.g. title rows above the header: let the tool's reader find it
    from .reconcile import read_ledger
    return read_ledger(str(p), mapping), "supplier_gstin"


def anonymise_files(pr_path: str, b2b_path: str, out_dir: str, key: str, pr_map=None, b2b_map=None,
                    mask_invoices: bool = False) -> dict[str, str]:
    """Outputs are named anon_pr.csv and anon_b2b.csv: input file names often carry the client's name."""
    kb = key.encode()
    (pr, cp), (b2b, cb) = _load(pr_path, pr_map), _load(b2b_path, b2b_map)
    m = build_mapping(pr[cp].tolist() + b2b[cb].tolist(), kb)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for tag, df, col, name in [("pr", pr, cp, "anon_pr.csv"), ("b2b", b2b, cb, "anon_b2b.csv")]:
        df = df.drop(columns=[c for c in _name_columns(df) + _unrecognised_columns(df) if c != col and c in df.columns])
        df[col] = df[col].map(lambda v: m.get(str(v).strip().upper(), v) if isinstance(v, str) else v)
        if mask_invoices:
            for c in _invoice_columns(df):
                df[c] = df[c].map(lambda v: mask_invoice(v, kb))
        paths[tag] = str(out / name)
        df.to_csv(paths[tag], index=False)
    # read by `reconcile run` / `certify`: a certificate computed on unmasked numbers does not cover masked ones
    (out / META_FILE).write_text(json.dumps(dict(tool="gstrecon.anonymise", invoice_numbers_masked=bool(mask_invoices),
                                                 files=dict(pr="anon_pr.csv", b2b="anon_b2b.csv")), indent=1))
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr", required=True); ap.add_argument("--b2b", required=True)
    ap.add_argument("--out-dir", default="anonymised")
    ap.add_argument("--key-file", help="file holding the secret key; created with a random key if it does not exist")
    ap.add_argument("--pr-map", default=None, help="JSON column mapping for the register (as for gstrecon.reconcile)")
    ap.add_argument("--b2b-map", default=None, help="JSON column mapping for a GSTR-2B CSV with unusual headers")
    ap.add_argument("--mask-invoice-numbers", action="store_true",
                    help="also replace invoice numbers by a keyed character substitution (look-alike characters and "
                         "fiscal-year tokens kept); see README for what this costs")
    a = ap.parse_args()
    if a.key_file:
        kf = Path(a.key_file)
        if not kf.exists():
            kf.write_text(secrets.token_hex(32)); print(f"new key written to {kf} - keep it private, reuse it for other months")
        key = kf.read_text().strip()
    else:
        key = secrets.token_hex(32); print("random one-off key used (pass --key-file to keep months linkable)")
    p = anonymise_files(a.pr, a.b2b, a.out_dir, key, a.pr_map, a.b2b_map, mask_invoices=a.mask_invoice_numbers)
    print(f"wrote {p['pr']} and {p['b2b']}; supplier GSTINs replaced, name columns dropped")


if __name__ == "__main__":
    main()
