"""Status classification and ITC at risk (study protocol, Part 9), shared by every method.

Linked books row (one-to-one or grouped; amounts summed over the group):
    ok                 taxable value and tax within config.TOLERANCE_RS and the tax head agrees
    amount_mismatch    taxable value or tax differs by more
    tax_head_mismatch  amounts agree but the head (IGST vs CGST+SGST) does not
Unlinked books row: duplicate if it closely resembles an earlier row of the same supplier (same amounts, date within
7 days, similar invoice number), else missing_in_2b.  Unlinked GSTR-2B row: missing_in_books (a linked one: ok, its books row carries the status).
ITC at risk: full tax on missing_in_2b and duplicate rows, plus the excess of books tax over 2B tax on amount_mismatch
rows. Credit notes carry negative tax and debit notes positive, so they net against the original invoice's exposure
(a separate document type, linked to its own 2B note).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from . import config as C

STATUSES = ["ok", "amount_mismatch", "tax_head_mismatch", "missing_in_2b", "duplicate"]


def classify(B: pd.DataFrame, G: pd.DataFrame, links: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """links: DataFrame(i, j) (several rows per i or per j for groups). Returns (books status, 2B status)."""
    tol = C.TOLERANCE_RS
    sb = np.full(len(B), "", dtype=object); sg = np.full(len(G), "missing_in_books", dtype=object)
    if len(links):
        L = links[["i", "j"]].astype(int)
        sg[L["j"].unique()] = "ok"
        ni = L["i"].map(L["i"].value_counts()).to_numpy(); nj = L["j"].map(L["j"].value_counts()).to_numpy()
        one = (ni == 1) & (nj == 1)  # plain one-to-one links: vectorised
        if one.any():
            i1, j1 = L["i"].to_numpy()[one], L["j"].to_numpy()[one]
            bad_amt = ((np.abs(B["taxable"].to_numpy()[i1] - G["taxable"].to_numpy()[j1]) > tol)
                       | (np.abs(B["tax"].to_numpy()[i1] - G["tax"].to_numpy()[j1]) > tol))
            bad_head = B["head"].to_numpy()[i1] != G["head"].to_numpy()[j1]
            sb[i1] = np.where(bad_amt, "amount_mismatch", np.where(bad_head, "tax_head_mismatch", "ok"))
        L = L[~one]
        # groups: each books row with its 2B rows, merged through shared 2B rows
        comp = {}
        for i, j in zip(L["i"], L["j"]):
            comp.setdefault(("g", j), set()).add(i)
        for i, grp in L.groupby("i")["j"]:
            js = list(grp)
            ii = set().union(*[comp[("g", j)] for j in js])
            bt, btx = B.loc[list(ii), "taxable"].sum(), B.loc[list(ii), "tax"].sum()
            gt, gtx = G.loc[js, "taxable"].sum(), G.loc[js, "tax"].sum()
            if abs(bt - gt) > tol or abs(btx - gtx) > tol:
                st = "amount_mismatch"
            elif set(B.loc[list(ii), "head"]) != set(G.loc[js, "head"]):
                st = "tax_head_mismatch"
            else:
                st = "ok"
            sb[i] = st
    un = np.flatnonzero(sb == "")
    if len(un):
        # duplicate: an EARLIER row (by date, then position) of the same supplier with amounts within tolerance, date
        # within 7 days and a similar invoice number (normalised Levenshtein >= 0.8); otherwise missing_in_2b
        sb[un] = "missing_in_2b"
        A = pd.DataFrame(dict(k=np.arange(len(B)), g=B["gstin_c"].to_numpy(), d=B["date"].to_numpy("datetime64[D]"),
                              t=B["taxable"].to_numpy(float), x=B["tax"].to_numpy(float), n=B["inv_n"].to_numpy()))
        m = A.iloc[un].merge(A, on="g", suffixes=("", "_p"))
        dd = (m["d"] - m["d_p"]).dt.days.to_numpy()
        m = m[(dd >= 0) & (dd <= 7) & ((dd > 0) | (m["k_p"] < m["k"])) & (m["k_p"] != m["k"])
              & ((m["t"] - m["t_p"]).abs() <= tol) & ((m["x"] - m["x_p"]).abs() <= tol)]
        if len(m):
            sim = np.array([Levenshtein.normalized_similarity(a, b) for a, b in zip(m["n"], m["n_p"])])
            sb[np.unique(m.loc[sim >= 0.8, "k"].to_numpy())] = "duplicate"
    return sb, sg


def itc_at_risk(B: pd.DataFrame, G: pd.DataFrame, links: pd.DataFrame, sb: np.ndarray) -> float:
    """Rupees: full (signed) tax of missing_in_2b and duplicate rows + excess of books over 2B tax on amount_mismatch."""
    risk = float(B.loc[np.isin(sb, ["missing_in_2b", "duplicate"]), "tax"].sum())
    if len(links):
        L = links[["i", "j"]].astype(int)
        for i, grp in L.groupby("i")["j"]:
            if sb[i] == "amount_mismatch":
                risk += max(float(B.at[i, "tax"] - G.loc[list(grp), "tax"].sum()), 0.0)
    return max(risk, 0.0)


def true_statuses(d: dict) -> tuple[np.ndarray, np.ndarray]:
    return d["truth_books"]["true_status"].to_numpy(object), d["truth_2b"]["true_status"].to_numpy(object)


def true_links_frame(d: dict) -> pd.DataFrame:
    bi = {r: k for k, r in enumerate(d["books"]["row_id"])}; gi = {r: k for k, r in enumerate(d["gstr2b"]["row_id"])}
    rows = [(bi[r], gi[j]) for r, t in zip(d["truth_books"]["row_id"], d["truth_books"]["true_2b_id"].fillna(""))
            for j in str(t).split(";") if j]
    return pd.DataFrame(rows, columns=["i", "j"])
