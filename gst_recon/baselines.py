"""Baselines (study protocol, Part 4.2). Each returns links as a DataFrame (i = books row, j = GSTR-2B row),
one-to-one. All work on the cleaned frames from clean.prepare.

  M0 exact key        GSTIN + invoice number exactly as typed; zero tolerance (taxable and tax equal)
  M1 rules            cleaned GSTIN + serial; Rs 2 tolerance on taxable value and tax
  M2 rules + fuzzy    M1, then for unmatched rows: same supplier, amounts within Rs 2, date within 7 days,
                      Levenshtein similarity >= 0.5 (rapidfuzz)
  M4 record linkage   Fellegi-Sunter via the recordlinkage package (ECM classifier, unsupervised EM) on the
                      candidate pairs, resolved one-to-one by the Hungarian algorithm on the match probability
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from . import config as C


def _greedy(pairs: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Accept pairs in the given order while both rows are free (deterministic one-to-one)."""
    pairs = pairs.sort_values(order + ["i", "j"], kind="stable")
    ui, uj, keep = set(), set(), []
    for i, j in zip(pairs["i"], pairs["j"]):
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); keep.append((i, j))
    return pd.DataFrame(keep, columns=["i", "j"]).astype(int) if keep else pd.DataFrame(dict(i=[], j=[]), dtype=int)


def _join(B, G, left_on, right_on):
    b = B.reset_index().rename(columns={"index": "i"}); g = G.reset_index().rename(columns={"index": "j"})
    m = b.merge(g, left_on=left_on, right_on=right_on, suffixes=("_b", "_g"))
    m["ddays"] = (m["date_b"] - m["date_g"]).abs().dt.days
    return m


def m0_exact(B, G) -> pd.DataFrame:
    b = B.assign(gk=B["gstin"].astype(str), ik=B["inv_no"].astype(str))
    g = G.assign(gk=G["gstin"].astype(str), ik=G["inv_no"].astype(str))
    m = _join(b, g, ["gk", "ik"], ["gk", "ik"])
    m = m[(m["taxable_b"] == m["taxable_g"]) & (m["tax_b"] == m["tax_g"])]
    return _greedy(m, ["ddays"])


def _m1_pairs(B, G):
    m = _join(B[B["serial"].notna()], G[G["serial"].notna()], ["gstin_c", "serial"], ["gstin_c", "serial"])
    tol = C.TOLERANCE_RS
    return m[((m["taxable_b"] - m["taxable_g"]).abs() <= tol) & ((m["tax_b"] - m["tax_g"]).abs() <= tol)]


def m1_rules(B, G) -> pd.DataFrame:
    return _greedy(_m1_pairs(B, G), ["ddays"])


def m2_fuzzy(B, G) -> pd.DataFrame:
    first = m1_rules(B, G)
    Bu = B.drop(index=first["i"]); Gu = G.drop(index=first["j"])
    m = _join(Bu, Gu, ["gstin_c"], ["gstin_c"])
    tol = C.TOLERANCE_RS
    m = m[((m["taxable_b"] - m["taxable_g"]).abs() <= tol) & ((m["tax_b"] - m["tax_g"]).abs() <= tol)
          & (m["ddays"] <= C.M2_DATE_DAYS)].copy()
    m["lev"] = [Levenshtein.normalized_similarity(a, b) for a, b in zip(m["inv_n_b"], m["inv_n_g"])]
    m = m[m["lev"] >= C.M2_LEV_MIN].assign(neg=lambda d: -d["lev"])
    return pd.concat([first, _greedy(m, ["neg", "ddays"])], ignore_index=True)


def m4_record_linkage(B, G, feats: pd.DataFrame) -> pd.DataFrame:
    """Fellegi-Sunter (recordlinkage ECMClassifier) on binary comparison vectors of the candidate pairs."""
    import recordlinkage
    if not len(feats):
        return pd.DataFrame(dict(i=[], j=[]), dtype=int)
    X = pd.DataFrame({
        "gstin": (feats["gstin_eq_typed"] > 0) | (feats["gstin_repaired"] > 0),
        "serial": feats["serial_eq"] > 0,
        "inv_close": feats["inv_jw"] >= 0.85,
        "taxable": np.expm1(feats["taxable_absdiff_log"]) <= C.TOLERANCE_RS,
        "tax": np.expm1(feats["tax_absdiff_log"]) <= C.TOLERANCE_RS,
        "date": feats["date_diff"] <= C.M2_DATE_DAYS,
        "head": feats["head_eq"] > 0,
    }).astype(int)
    X.index = pd.MultiIndex.from_arrays([feats["i"].to_numpy(), feats["j"].to_numpy()])
    ecm = recordlinkage.ECMClassifier(binarize=None)
    ecm.fit(X)
    p = np.asarray(ecm.prob(X), float)
    from .model import hungarian
    keep = p >= 0.5
    if not keep.any():
        return pd.DataFrame(dict(i=[], j=[]), dtype=int)
    grp = B["gstin_c"].to_numpy()[feats["i"].to_numpy()[keep]]
    L = hungarian(feats["i"].to_numpy()[keep], feats["j"].to_numpy()[keep], p[keep], grp, floor=0.5)
    return L[["i", "j"]]
