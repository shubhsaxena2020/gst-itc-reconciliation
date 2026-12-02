"""Evaluation (study protocol, Part 10): link and status metrics, workload, safety, money, calibration, risk;
paired Wilcoxon tests. The ONLY module (with run_experiments) that reads the ground-truth tables."""
from __future__ import annotations

import numpy as np
import pandas as pd


def true_links(d: dict) -> set[tuple[int, int]]:
    """(books index, 2B index) pairs of the true links, grouped links included."""
    bi = {r: k for k, r in enumerate(d["books"]["row_id"])}; gi = {r: k for k, r in enumerate(d["gstr2b"]["row_id"])}
    out = set()
    for rid, t in zip(d["truth_books"]["row_id"], d["truth_books"]["true_2b_id"].fillna("")):
        for j in str(t).split(";"):
            if j:
                out.add((bi[rid], gi[j]))
    return out


def link_metrics(pred: pd.DataFrame, truth: set) -> dict:
    p = set(zip(pred["i"].astype(int), pred["j"].astype(int)))
    tp = len(p & truth)
    prec = tp / len(p) if p else 0.0; rec = tp / len(truth) if truth else 0.0
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                predicted=len(p), true=len(truth), correct=tp)


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 15) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            out.append(dict(lo=float(lo), hi=float(hi), n=int(m.sum()), mean_p=float(p[m].mean()), freq=float(y[m].mean())))
    return out


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def wilcoxon(a, b) -> dict:
    """Paired Wilcoxon signed-rank test across seeds (two-sided); all-equal pairs give p = 1."""
    from scipy.stats import wilcoxon as w
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return dict(statistic=0.0, p=1.0, n=len(a), mean_diff=0.0)
    r = w(a, b)
    return dict(statistic=float(r.statistic), p=float(r.pvalue), n=len(a), mean_diff=float(np.mean(a - b)))
