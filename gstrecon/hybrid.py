"""Rule-first hybrid: a strict rule clears what it is sure of; the certified model handles only the residual.

The certificate covers the COMBINED policy: for each model threshold the binomial test counts the rule's clearances
and errors on the calibration data plus the model's. The fixed sequence starts with the rule alone, so if the rule
itself cannot be certified at alpha, nothing is cleared.
"""
from __future__ import annotations

import numpy as np

from .risk import binom_pvalue


def rule_unique(items, accept) -> tuple[np.ndarray, np.ndarray]:
    """Clear (i, j) when accept(f) holds for exactly one candidate of i and j is accepted for no other row."""
    A_, C_ = [], []
    for c, pr, b2b, f in items:
        a = np.full(len(pr), -1); clear = np.zeros(len(pr), bool)
        if len(f):
            ok = f[accept(f)]
            ci, cj = ok.groupby("i").size(), ok.groupby("j").size()
            for i, j in zip(ok.i.to_numpy(), ok.j.to_numpy()):
                if ci[i] == 1 and cj[j] == 1:
                    a[int(i)] = int(j); clear[int(i)] = True
        A_.append(a); C_.append(clear)
    return np.concatenate(A_), np.concatenate(C_)


def residual_items(items, rule_a):
    """Drop candidate pairs that touch a row the rule cleared or a GSTR-2B/ledger line it used."""
    out, k = [], 0
    for c, pr, b2b, f in items:
        a = rule_a[k:k + len(pr)]; k += len(pr)
        used_i = set(np.where(a >= 0)[0].tolist()); used_j = set(a[a >= 0].tolist())
        g = f[~f.i.isin(used_i) & ~f.j.isin(used_j)].reset_index(drop=True) if len(f) else f
        out.append((c, pr, b2b, g))
    return out


def certify_combined(n_rule, k_rule, conf, false, grid, alpha, delta=0.1):
    """Fixed-sequence LTT for 'rule clears + model clears conf >= lam', strict -> lenient.
    Returns (rule_certified, lam); lam = +inf means the model adds nothing."""
    if n_rule == 0 or binom_pvalue(k_rule, n_rule, alpha) > delta:
        return False, np.inf
    order = np.argsort(-conf); cs, fs = conf[order], np.cumsum(false[order])
    lam_ok = np.inf
    for lam in grid:
        m = int(np.searchsorted(-cs, -lam, side="right"))
        if binom_pvalue(k_rule + (int(fs[m - 1]) if m else 0), n_rule + m, alpha) <= delta:
            lam_ok = lam
        else:
            break
    return True, lam_ok
