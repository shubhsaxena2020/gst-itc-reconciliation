"""Candidate generation (blocking) and pair features for PR x GSTR-2B rows."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.fuzz import ratio

from .normalize import gstin_variants, prepare

FEATURES = [
    "gstin_eq", "gstin_fixed_eq", "pan_eq", "gstin_ham", "pr_gstin_ok",
    "inv_raw_eq", "inv_norm_eq", "inv_digits_eq", "inv_sim", "inv_jw", "inv_lev", "inv_num_logdiff",
    "taxable_absdiff_log", "taxable_reldiff", "itc_absdiff_log", "total_reldiff", "rate_eq", "tax_type_eq",
    "doc_eq", "sign_eq", "date_diff", "date_swap_eq", "log_itc",
    "n_cand_pr", "n_cand_b2b", "sim_rank", "sim_gap", "amt_rank", "n_same_amount",
]
# Optional extension (item 8, 28 Nov 2026), aimed at the residual errors: typo'd running numbers that collide with a
# same-amount sibling of the same supplier, and rate/tax-only mismatches. Computed always; used only by scorers built
# with FEATURES + EXTRA_FEATURES, so models trained on FEATURES are unchanged.
EXTRA_FEATURES = [
    "sib_n_2b", "sib_n_pr", "sib_sim_margin", "sib_sim_margin_pr", "sib_date_rank", "sib_date_rank_pr",
    "n_exact_i", "n_exact_j", "inv_transpose", "inv_ocr_eq", "inv_tail_diff", "tax_reldiff", "rate_absdiff",
]
_OCR = str.maketrans("OILSBZ", "011582")


def _num(s: str) -> float:
    try:
        return float(s) if s else np.nan
    except ValueError:
        return np.nan


def candidates(pr: pd.DataFrame, b2b: pd.DataFrame) -> pd.DataFrame:
    """Blocking: a PR row is compared with 2B rows that share the supplier GSTIN
    (or one of its checksum corrections), the supplier PAN, or the invoice numeric core."""
    by_gstin, by_pan, by_digits = defaultdict(list), defaultdict(list), defaultdict(list)
    for j, (g, pan, dk) in enumerate(zip(b2b["supplier_gstin"], b2b["pan"], b2b["inv_digits"])):
        by_gstin[g].append(j); by_pan[pan].append(j)
        if dk and len(dk) >= 2:
            by_digits[dk].append(j)
    pairs = set()
    for i, (g, pan, dk) in enumerate(zip(pr["supplier_gstin"], pr["pan"], pr["inv_digits"])):
        for gv in gstin_variants(g):
            pairs.update((i, j) for j in by_gstin.get(gv, ()))
        pairs.update((i, j) for j in by_pan.get(pan, ()))
        if dk and len(dk) >= 2:
            pairs.update((i, j) for j in by_digits.get(dk, ()) if len(by_digits[dk]) <= 25)
    if not pairs:
        return pd.DataFrame(columns=["i", "j"])
    return pd.DataFrame(sorted(pairs), columns=["i", "j"])


def pair_features(pr: pd.DataFrame, b2b: pd.DataFrame, cand: pd.DataFrame) -> pd.DataFrame:
    i, j = cand["i"].to_numpy(), cand["j"].to_numpy()
    P, B = pr.iloc[i].reset_index(drop=True), b2b.iloc[j].reset_index(drop=True)
    f = pd.DataFrame({"i": i, "j": j})
    has_g = (P.supplier_gstin.values != "") & (B.supplier_gstin.values != "")
    has_inv = (P.inv_norm.values != "") & (B.inv_norm.values != "")  # a blank number on both sides is not a match
    f["gstin_eq"] = ((P.supplier_gstin.values == B.supplier_gstin.values) & has_g).astype(int)
    # plain lists for the per-pair string loops (iterating pandas string arrays boxes every element)
    pg, bg_ = P.supplier_gstin.tolist(), B.supplier_gstin.tolist()
    pn, bn = P.inv_norm.tolist(), B.inv_norm.tolist()
    f["gstin_fixed_eq"] = [int(bg in gstin_variants(pg_)) for pg_, bg in zip(pg, bg_)]
    f["pan_eq"] = ((P.pan.values == B.pan.values) & has_g).astype(int)
    f["gstin_ham"] = [sum(a != b for a, b in zip(x, y)) + abs(len(x) - len(y)) for x, y in zip(pg, bg_)]
    f["pr_gstin_ok"] = P.gstin_ok.values.astype(int)
    f["inv_raw_eq"] = ((P.inv_raw.values == B.inv_raw.values) & has_inv).astype(int)
    f["inv_norm_eq"] = ((P.inv_norm.values == B.inv_norm.values) & has_inv).astype(int)
    f["inv_digits_eq"] = ((P.inv_digits.values == B.inv_digits.values) & (P.inv_digits.values != "")).astype(int)
    f["inv_sim"] = [ratio(a, b) / 100.0 if a and b else 0.0 for a, b in zip(pn, bn)]
    f["inv_jw"] = [JaroWinkler.similarity(a, b) if a and b else 0.0 for a, b in zip(pn, bn)]
    f["inv_lev"] = [Levenshtein.distance(a, b) for a, b in zip(pn, bn)]
    a_num = np.array([_num(x) for x in P.inv_digits.tolist()]); b_num = np.array([_num(x) for x in B.inv_digits.tolist()])
    f["inv_num_logdiff"] = np.nan_to_num(np.log1p(np.abs(a_num - b_num)), nan=12.0)
    dt = np.abs(P.taxable.values - B.taxable.values)
    f["taxable_absdiff_log"] = np.log1p(dt)
    f["taxable_reldiff"] = dt / np.maximum(np.abs(B.taxable.values), 1.0)
    f["itc_absdiff_log"] = np.log1p(np.abs(P.itc.values - B.itc.values))
    f["total_reldiff"] = np.abs(P.total.values - B.total.values) / np.maximum(np.abs(B.total.values), 1.0)
    f["rate_eq"] = (P.rate.values == B.rate.values).astype(int)
    f["tax_type_eq"] = (P.tax_type.values == B.tax_type.values).astype(int)
    f["doc_eq"] = (P.doc_type.values == B.doc_type.values).astype(int)
    f["sign_eq"] = (np.sign(P.taxable.values) == np.sign(B.taxable.values)).astype(int)
    pd_, bd = pd.to_datetime(P.inv_date), pd.to_datetime(B.inv_date)
    f["date_diff"] = (pd_ - bd).dt.days.abs().clip(upper=90).values
    xd, xm, yd, ym = pd_.dt.day.to_numpy(), pd_.dt.month.to_numpy(), bd.dt.day.to_numpy(), bd.dt.month.to_numpy()
    f["date_swap_eq"] = ((xd <= 12) & (xm == yd) & (xd == ym)).astype(int)  # NaT -> NaN -> False, as before
    f["log_itc"] = np.log1p(np.abs(P.itc.values))
    # context: how crowded the neighbourhood is (sibling invoices, recurring amounts)
    comp = 0.6 * f["inv_sim"] + 0.4 * (1 - np.minimum(f["taxable_reldiff"] * 20, 1))
    f["_comp"] = comp
    f["n_cand_pr"] = f.groupby("i")["j"].transform("size")
    f["n_cand_b2b"] = f.groupby("j")["i"].transform("size")
    f["sim_rank"] = f.groupby("i")["_comp"].rank(ascending=False, method="min")
    best = f.groupby("i")["_comp"].transform("max")
    second = _second_largest(f["i"].to_numpy(), f["_comp"].to_numpy())
    f["sim_gap"] = np.where(f["_comp"] >= best, best - second, f["_comp"] - best)
    f["amt_rank"] = f.groupby("i")["taxable_reldiff"].rank(method="min")
    amt_key = B.supplier_gstin.astype(str) + "|" + B.taxable.round(0).astype(str)
    f["n_same_amount"] = amt_key.map(amt_key.value_counts()).values
    _extra_features(f, P, B, pr, b2b)
    return f.drop(columns=["_comp"])


def _second_largest(group: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Per row, the second-largest value of its group (ties count twice; 0.0 for a group of one). Same result as
    groupby(group).transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else 0.0), without a Python call per group
    (that lambda was 60% of the feature time on large months)."""
    order = np.lexsort((-value, group))                 # by group, largest value first
    g = group[order]
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])  # first position of each group in the sorted order
    size = np.diff(np.r_[start, len(g)])
    sec = np.where(size > 1, value[order][np.minimum(start + 1, len(g) - 1)], 0.0)
    out = np.empty(len(value))
    out[order] = np.repeat(sec, size)
    return out


def _key(df: pd.DataFrame) -> pd.Series:
    """Sibling key: same supplier GSTIN and the same taxable value to the rupee."""
    return df.supplier_gstin.astype(str) + "|" + df.taxable.round(0).astype(str)


def _other_max(f: pd.DataFrame, keys: list[str], col: str) -> tuple[np.ndarray, np.ndarray]:
    """Group size and, per row, the largest value of `col` among the OTHER rows of its group (-inf if none)."""
    g = f.groupby(keys, sort=False)[col]
    n = g.transform("size").to_numpy(); best = g.transform("max").to_numpy()
    s = f[keys + [col]].sort_values(col, ascending=False, kind="stable")
    cc = s.groupby(keys, sort=False).cumcount().to_numpy()
    sec = pd.Series(np.where(cc == 1, s[col].to_numpy(), -np.inf), index=s.index)
    sec = sec.groupby([s[k] for k in keys], sort=False).transform("max").reindex(f.index).to_numpy()
    return n, np.where(f[col].to_numpy() >= best, sec, best)


def _transposed(a: str, b: str) -> int:
    if len(a) != len(b) or a == b:
        return 0
    d = [k for k in range(len(a)) if a[k] != b[k]]
    return int(len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])


def _tail_diff(a: str, b: str) -> int:
    """0 if equal; |digit difference| if they differ only in one of the last two characters (both digits); else 10."""
    if a == b:
        return 0
    if len(a) != len(b):
        return 10
    d = [k for k in range(len(a)) if a[k] != b[k]]
    if len(d) == 1 and d[0] >= len(a) - 2 and a[d[0]].isdigit() and b[d[0]].isdigit():
        return abs(int(a[d[0]]) - int(b[d[0]]))
    return 10


def _extra_features(f: pd.DataFrame, P: pd.DataFrame, B: pd.DataFrame, pr: pd.DataFrame, b2b: pd.DataFrame) -> None:
    kb_all, kp_all = _key(b2b), _key(pr)
    kb, kp = _key(B).to_numpy(), _key(P).to_numpy()
    f["sib_n_2b"] = pd.Series(kb).map(kb_all.value_counts()).to_numpy() - 1  # other 2B rows: same supplier, same amount
    f["sib_n_pr"] = pd.Series(kp).map(kp_all.value_counts()).to_numpy() - 1
    f["_kb"], f["_kp"] = kb, kp
    # margins and date ranks among siblings: row i against j's same-amount siblings, and j against i's siblings
    n, other = _other_max(f, ["i", "_kb"], "inv_sim")
    f["sib_sim_margin"] = np.where(n > 1, f["inv_sim"].to_numpy() - other, 1.0)
    f["sib_date_rank"] = f.groupby(["i", "_kb"], sort=False)["date_diff"].rank(method="min").to_numpy()
    n, other = _other_max(f, ["j", "_kp"], "inv_sim")
    f["sib_sim_margin_pr"] = np.where(n > 1, f["inv_sim"].to_numpy() - other, 1.0)
    f["sib_date_rank_pr"] = f.groupby(["j", "_kp"], sort=False)["date_diff"].rank(method="min").to_numpy()
    f["n_exact_i"] = f.groupby("i")["inv_norm_eq"].transform("sum").to_numpy()
    f["n_exact_j"] = f.groupby("j")["inv_norm_eq"].transform("sum").to_numpy()
    del f["_kb"], f["_kp"]
    a, b = P.inv_norm.to_numpy(), B.inv_norm.to_numpy()
    f["inv_transpose"] = [_transposed(x, y) for x, y in zip(a, b)]
    f["inv_ocr_eq"] = [int(x != y and x.translate(_OCR) == y.translate(_OCR)) for x, y in zip(a, b)]
    f["inv_tail_diff"] = [_tail_diff(x, y) for x, y in zip(a, b)]
    f["tax_reldiff"] = np.abs(P.itc.values - B.itc.values) / np.maximum(np.abs(B.itc.values), 1.0)
    f["rate_absdiff"] = np.abs(P.rate.values.astype(float) - B.rate.values.astype(float))


def build(case, with_labels: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pr, b2b = prepare(case.pr), prepare(case.b2b)
    cand = candidates(pr, b2b)
    feats = pair_features(pr, b2b, cand) if len(cand) else pd.DataFrame(columns=["i", "j"] + FEATURES + EXTRA_FEATURES)
    if with_labels and len(feats):
        feats["y"] = (pr["true_2b"].to_numpy()[feats["i"].to_numpy()] == feats["j"].to_numpy()).astype(int)
    feats["case"] = case.case_id
    return pr, b2b, feats
