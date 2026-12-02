"""Matchers: baselines and the proposed risk-aware learned matcher.

Every matcher returns, for each PR row of a case, an assigned GSTR-2B index
(-1 = none) and a confidence score; a separate decision rule turns these into
CLEAR / REFER. Deterministic baselines clear exactly what their rule accepts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import FEATURES


# ------------------------------------------------------------------ assignment
# Largest dense cost matrix (cells) solved in one piece, about 160 MB. Every month in the experiments is far below it,
# so their results are unchanged; above it (very large registers) the problem is solved per connected component.
DENSE_LIMIT = 20_000_000


def _solve_dense(f: np.ndarray, w: np.ndarray) -> list[tuple[int, int]]:
    """Exact assignment for candidate pairs f (i, j) with gains w; each row may stay unassigned at gain 0."""
    rows = np.unique(f[:, 0]); cols = np.unique(f[:, 1])
    ri = {r: k for k, r in enumerate(rows)}; ci = {c: k for k, c in enumerate(cols)}
    big = 1e6
    cost = np.full((len(rows), len(cols) + len(rows)), big)
    cost[np.arange(len(rows)), len(cols) + np.arange(len(rows))] = 0.0  # stay unassigned
    for (i, j), wij in zip(f, w):
        cost[ri[i], ci[j]] = -wij
    r_idx, c_idx = linear_sum_assignment(cost)
    return [(int(rows[r]), int(cols[c])) for r, c in zip(r_idx, c_idx) if c < len(cols) and cost[r, c] < big / 2]


def _solve_components(f: np.ndarray, w: np.ndarray) -> list[tuple[int, int]]:
    """The same optimum, solved separately on each connected component of the candidate graph (rows that share no
    candidate, directly or through other rows, cannot compete for a GSTR-2B line, so the problem separates exactly)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows, ri = np.unique(f[:, 0], return_inverse=True); cols, ci = np.unique(f[:, 1], return_inverse=True)
    nr, nc = len(rows), len(cols)
    g = coo_matrix((np.ones(len(f)), (ri, nr + ci)), shape=(nr + nc, nr + nc))
    _, label = connected_components(g, directed=False)
    comp = label[ri]
    order = np.argsort(comp, kind="stable"); bounds = np.flatnonzero(np.diff(comp[order])) + 1
    out = []
    for idx in np.split(order, bounds):
        out.extend(_solve_dense(f[idx], w[idx]))
    return out


def one_to_one(feats: pd.DataFrame, score: np.ndarray, n_pr: int, n_b2b: int,
               floor: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood one-to-one assignment over candidate pairs.

    Maximises the sum of log p over matched pairs; each PR row may instead stay
    unassigned at the cost of log(floor). So the assignment PROPOSES a partner
    for every row that has any candidate above the floor (even a weak one) and
    resolves competition between rows for the same GSTR-2B entry; whether a
    proposal is actually cleared is decided afterwards by the risk layer.
    Returns (assigned_j, assigned_score) per PR row.
    """
    assigned = np.full(n_pr, -1, dtype=int)
    a_score = np.zeros(n_pr)
    keep = score >= floor
    if not keep.any():
        return assigned, a_score
    f = feats.loc[keep, ["i", "j"]].to_numpy()
    s = np.clip(score[keep], 1e-6, 1.0)
    w = np.log(s) - np.log(floor)  # gain over leaving the row unassigned
    n_rows, n_cols = len(np.unique(f[:, 0])), len(np.unique(f[:, 1]))
    pairs = _solve_dense(f, w) if n_rows * (n_cols + n_rows) <= DENSE_LIMIT else _solve_components(f, w)
    sc = {(i, j): v for (i, j), v in zip(map(tuple, f), score[keep])}
    for i, j in pairs:
        assigned[i] = j
        a_score[i] = sc[(i, j)]
    return assigned, a_score


def greedy_one_to_one(feats: pd.DataFrame, score: np.ndarray, n_pr: int, accept: np.ndarray):
    order = np.argsort(-score, kind="stable")  # stable: identical tie-breaking across numpy versions
    used_i, used_j = set(), set()
    assigned = np.full(n_pr, -1, dtype=int); a_score = np.zeros(n_pr)
    I, J = feats["i"].to_numpy(), feats["j"].to_numpy()
    for k in order:
        if not accept[k]:
            continue
        i, j = I[k], J[k]
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j); assigned[i] = j; a_score[i] = score[k]
    return assigned, a_score


# ------------------------------------------------------------------ baselines
def exact_key(feats, n_pr, n_b2b):
    acc = ((feats.gstin_eq == 1) & (feats.inv_raw_eq == 1) & (feats.taxable_absdiff_log == 0) & (feats.date_diff == 0)).to_numpy()
    return greedy_one_to_one(feats, acc.astype(float), n_pr, acc)


def rule_based(feats, n_pr, n_b2b, tol: float = 1.0):
    acc = ((feats.gstin_eq == 1) & (feats.inv_norm_eq == 1) & (np.expm1(feats.taxable_absdiff_log) <= tol)
           & (feats.rate_eq == 1) & (feats.date_diff <= 31)).to_numpy()
    # rule tools refuse ambiguous hits: more than one acceptable 2B row for a PR row
    amb = feats.assign(a=acc).groupby("i")["a"].transform("sum").to_numpy() > 1
    acc = acc & ~amb
    return greedy_one_to_one(feats, acc.astype(float), n_pr, acc)


def fuzzy(feats, n_pr, n_b2b, threshold: float = 0.85):
    amt = 1 - np.minimum(feats.taxable_reldiff.to_numpy() * 20, 1)
    score = 0.6 * feats.inv_sim.to_numpy() + 0.4 * amt
    same_party = ((feats.gstin_eq == 1) | (feats.pan_eq == 1) | (feats.gstin_fixed_eq == 1)).to_numpy()
    acc = same_party & (score >= threshold)
    return greedy_one_to_one(feats, score, n_pr, acc)


class FellegiSunter:
    """Unsupervised Fellegi-Sunter record linkage with EM-estimated m/u probabilities."""

    COMP = ["c_party", "c_inv_exact", "c_inv_close", "c_amount", "c_date", "c_rate"]

    @staticmethod
    def comparisons(feats: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            ((feats.gstin_eq == 1) | (feats.gstin_fixed_eq == 1)).to_numpy(),
            (feats.inv_norm_eq == 1).to_numpy(),
            (feats.inv_sim >= 0.8).to_numpy(),
            (np.expm1(feats.taxable_absdiff_log) <= 1.0).to_numpy(),
            (feats.date_diff <= 3).to_numpy(),
            (feats.rate_eq == 1).to_numpy(),
        ]).astype(float)

    def fit(self, feats: pd.DataFrame, iters: int = 200) -> "FellegiSunter":
        g = self.comparisons(feats)
        m, u, p = np.full(g.shape[1], 0.9), np.full(g.shape[1], 0.2), 0.1
        for _ in range(iters):
            lm = np.prod(np.where(g, m, 1 - m), axis=1) * p
            lu = np.prod(np.where(g, u, 1 - u), axis=1) * (1 - p)
            r = lm / (lm + lu + 1e-300)
            p = r.mean()
            m = np.clip((r[:, None] * g).sum(0) / r.sum(), 1e-4, 1 - 1e-4)
            u = np.clip(((1 - r)[:, None] * g).sum(0) / (1 - r).sum(), 1e-4, 1 - 1e-4)
        self.m, self.u, self.p = m, u, p
        return self

    def posterior(self, feats: pd.DataFrame) -> np.ndarray:
        g = self.comparisons(feats)
        lm = np.prod(np.where(g, self.m, 1 - self.m), axis=1) * self.p
        lu = np.prod(np.where(g, self.u, 1 - self.u), axis=1) * (1 - self.p)
        return lm / (lm + lu + 1e-300)


# ------------------------------------------------------------------ learned scorer
class PairScorer:
    def __init__(self, seed: int = 0, features: list[str] | None = None):
        self.features = features or FEATURES
        self.clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                                  l2_regularization=1.0, early_stopping=True,
                                                  validation_fraction=0.15, random_state=seed)

    def fit(self, feats: pd.DataFrame) -> "PairScorer":
        self.clf.fit(feats[self.features].to_numpy(dtype=float), feats["y"].to_numpy())
        return self

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        if len(feats) == 0:
            return np.zeros(0)
        return self.clf.predict_proba(feats[self.features].to_numpy(dtype=float))[:, 1]
