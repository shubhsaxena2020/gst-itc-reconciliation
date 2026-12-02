"""Candidate generation and pair features (study protocol, Part 5).

Candidates: for each books row, the GSTR-2B rows with the same (repaired) supplier GSTIN and an invoice date within
+/- config.CAND_WINDOW_DAYS. Features use only the two rows and their candidate neighbours.
LEAKAGE RULE: this module never imports or reads the ground-truth tables (truth_books / truth_2b).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz.distance import JaroWinkler, Levenshtein

from . import config as C

GROUPS = {
    "gstin": ["gstin_eq_typed", "gstin_valid", "gstin_repaired"],
    "invoice": ["inv_eq_typed", "inv_eq_norm", "serial_eq", "inv_lev", "inv_jw", "serial_gap_log"],
    "date": ["date_diff"],
    "amount": ["taxable_absdiff_log", "taxable_reldiff", "tax_absdiff_log", "tax_reldiff", "head_eq", "doc_eq"],
    "context": ["rank_serial", "rank_amount", "n_cand", "n_cand_2b"],
}
FEATURES = [f for g in GROUPS.values() for f in g]


def candidates(B: pd.DataFrame, G: pd.DataFrame, window: int = C.CAND_WINDOW_DAYS) -> pd.DataFrame:
    """Pairs (i, j): same cleaned supplier GSTIN, |date difference| <= window days."""
    gb = G.groupby("gstin_c").indices
    gd = G["date"].to_numpy("datetime64[D]")
    rows_i, rows_j = [], []
    for g, idx in B.groupby("gstin_c").indices.items():
        js = gb.get(g)
        if js is None:
            continue
        bd = B["date"].to_numpy("datetime64[D]")[idx]
        diff = np.abs((bd[:, None] - gd[js][None, :]).astype(int))
        ii, jj = np.nonzero(diff <= window)
        rows_i.append(idx[ii]); rows_j.append(js[jj])
    if not rows_i:
        return pd.DataFrame(dict(i=np.zeros(0, int), j=np.zeros(0, int)))
    return pd.DataFrame(dict(i=np.concatenate(rows_i), j=np.concatenate(rows_j))).sort_values(["i", "j"]).reset_index(drop=True)


def pair_features(B: pd.DataFrame, G: pd.DataFrame, cand: pd.DataFrame) -> pd.DataFrame:
    i, j = cand["i"].to_numpy(), cand["j"].to_numpy()
    P, Q = B.iloc[i].reset_index(drop=True), G.iloc[j].reset_index(drop=True)
    f = pd.DataFrame(dict(i=i, j=j))
    f["gstin_eq_typed"] = (P["gstin"].str.strip().str.upper().to_numpy() == Q["gstin"].str.strip().str.upper().to_numpy()).astype(float)
    f["gstin_valid"] = P["gstin_valid"].to_numpy(float)
    f["gstin_repaired"] = P["gstin_repaired"].to_numpy(float)
    a, b = P["inv_no"].astype(str).tolist(), Q["inv_no"].astype(str).tolist()
    an, bn = P["inv_n"].tolist(), Q["inv_n"].tolist()
    f["inv_eq_typed"] = [float(x == y) for x, y in zip(a, b)]
    f["inv_eq_norm"] = [float(x == y) for x, y in zip(an, bn)]
    ps, qs = P["serial"].to_numpy(float), Q["serial"].to_numpy(float)
    f["serial_eq"] = np.where(np.isnan(ps) | np.isnan(qs), 0.0, (ps == qs).astype(float))
    f["inv_lev"] = [Levenshtein.normalized_similarity(x, y) for x, y in zip(an, bn)]
    f["inv_jw"] = [JaroWinkler.similarity(x, y) for x, y in zip(an, bn)]
    f["serial_gap_log"] = np.where(np.isnan(ps) | np.isnan(qs), 20.0, np.log1p(np.abs(ps - qs)))
    f["date_diff"] = np.abs((P["date"].to_numpy("datetime64[D]") - Q["date"].to_numpy("datetime64[D]")).astype(int)).astype(float)
    dt = np.abs(P["taxable"].to_numpy() - Q["taxable"].to_numpy())
    f["taxable_absdiff_log"] = np.log1p(dt)
    f["taxable_reldiff"] = dt / np.maximum(np.maximum(np.abs(P["taxable"].to_numpy()), np.abs(Q["taxable"].to_numpy())), 1.0)
    dx = np.abs(P["tax"].to_numpy() - Q["tax"].to_numpy())
    f["tax_absdiff_log"] = np.log1p(dx)
    f["tax_reldiff"] = dx / np.maximum(np.maximum(np.abs(P["tax"].to_numpy()), np.abs(Q["tax"].to_numpy())), 1.0)
    f["head_eq"] = (P["head"].to_numpy() == Q["head"].to_numpy()).astype(float)
    f["doc_eq"] = (P["doc_type"].to_numpy() == Q["doc_type"].to_numpy()).astype(float)
    # competition context: rank among the row's candidates by serial gap and by amount difference; candidate counts
    f["_sg"] = f["serial_gap_log"]; f["_ad"] = f["taxable_absdiff_log"]
    f["rank_serial"] = f.groupby("i")["_sg"].rank(method="min") - 1
    f["rank_amount"] = f.groupby("i")["_ad"].rank(method="min") - 1
    f["n_cand"] = f.groupby("i")["j"].transform("size").astype(float)
    f["n_cand_2b"] = f.groupby("j")["i"].transform("size").astype(float)
    return f.drop(columns=["_sg", "_ad"])


def build(B: pd.DataFrame, G: pd.DataFrame) -> pd.DataFrame:
    cand = candidates(B, G)
    if not len(cand):
        return pd.DataFrame(columns=["i", "j"] + FEATURES)
    f = pair_features(B, G, cand)
    assert not f[FEATURES].isna().any().any(), "feature matrix has missing values"  # Part 5 check
    return f
