"""Risk control and abstention (study protocol, Part 8).

Definitions (stated exactly, 8.1):
  auto-resolved   a books row whose model decision (link + status) is accepted without human review: its confidence
                  is at least the threshold t
  confidence      the calibrated probability of the row's chosen link; for a row with no link, one minus the highest
                  calibrated probability among its candidates (1 if it has none). Rows linked by the many-to-one subset
                  rule (grouped) have no model probability and always go to review (confidence 0).
  false clearance a books row that is a real exception (is_exception = 1) but is auto-resolved as ok
  risk            among auto-resolved rows whose predicted status is ok, the fraction that are real exceptions
  coverage        the fraction of all books rows that are auto-resolved
Also reported (our stricter earlier definition): among auto-resolved ok rows, the fraction not linked to their true
2B row (a genuine row cleared against the wrong line also counts).

Threshold (8.2): fixed-sequence testing on the calibration seeds. Grid from 0.999 down to 0.5; at each t count
n = auto-resolved ok rows and k = real exceptions among them; Clopper-Pearson upper bound
ucb(k, n, delta) = beta.ppf(1 - delta, k + 1, n - k); keep the first t whose bound <= alpha and stop at the first t
whose bound exceeds alpha. Grid points so strict that even zero exceptions could not pass (ucb(0, n) > alpha: too few
rows; with config.START_MARGIN = 1.5 the first tested point needs 1.5x that many, as in our GST tool, so one early
exception does not end the walk at once) are skipped before the walk starts; this looks only at counts of auto-resolved ok rows, never at labels, so the
order of tests is still fixed before any label is seen and the guarantee is unchanged. (Read literally, the walk
would stop at 0.999 whenever fewer than about ln(delta)/ln(1 - alpha) rows clear it.) The chosen t is then used,
unchanged, on the test seeds.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

from . import config as C


def ucb(k: int, n: int, delta: float) -> float:
    return 1.0 if n == 0 else (float(beta.ppf(1 - delta, k + 1, n - k)) if k < n else 1.0)


def grid() -> np.ndarray:
    hi, lo, n = C.THRESHOLD_GRID
    return np.linspace(hi, lo, n)


def row_confidence(n_books: int, f_i: np.ndarray, p_cal: np.ndarray, links) -> np.ndarray:
    """Confidence per books row from calibrated pair probabilities (see module doc)."""
    conf = np.ones(n_books)
    best = np.zeros(n_books)
    np.maximum.at(best, f_i, p_cal)
    conf[:] = 1.0 - best  # unlinked rows: 1 - highest candidate probability (1 if no candidate)
    one = links[links["grouped"] == 0]
    conf[one["i"].to_numpy(int)] = one["p_cal"].to_numpy(float)
    conf[links.loc[links["grouped"] == 1, "i"].to_numpy(int)] = 0.0
    return conf


def choose_threshold(conf: np.ndarray, pred_ok: np.ndarray, is_exc: np.ndarray, alpha: float,
                     delta: float = C.DELTA) -> dict:
    """Fixed-sequence walk down the grid on CALIBRATION rows; returns the threshold (inf if none certified)."""
    chosen = np.inf; path = []; skipped = 0
    for t in grid():
        auto_ok = (conf >= t) & pred_ok
        n = int(auto_ok.sum())
        if ucb(0, int(n / C.START_MARGIN), delta) > alpha:  # too few rows to pass with margin: skipped (counts only, no labels)
            skipped += 1
            continue
        k = int((auto_ok & is_exc).sum()); b = ucb(k, n, delta)
        path.append((float(t), n, k, b))
        if b <= alpha:
            chosen = float(t)
        else:
            break
    return dict(threshold=chosen, certified=bool(np.isfinite(chosen)), tested=len(path), skipped=skipped,
                last=dict(zip(("t", "n", "k", "ucb"), path[-1])) if path else None)


def outcome(conf, pred_ok, is_exc, wrong_link, t) -> dict:
    """Observed risk, coverage and review share at threshold t."""
    auto = conf >= t
    auto_ok = auto & pred_ok
    n = int(auto_ok.sum())
    return dict(coverage=float(auto.mean()), review_share=float(1 - auto.mean()), auto_ok=n,
                false_clear=int((auto_ok & is_exc).sum()), risk=float((auto_ok & is_exc).sum() / n) if n else 0.0,
                wrong_link_clear=int((auto_ok & wrong_link).sum()),
                risk_strict=float((auto_ok & (is_exc | wrong_link)).sum() / n) if n else 0.0)


def coverage_risk_curve(conf, pred_ok, is_exc, ts=None) -> list[dict]:
    ts = grid() if ts is None else ts
    out = []
    for t in ts:
        auto = conf >= t; ao = auto & pred_ok; n = int(ao.sum())
        out.append(dict(t=float(t), coverage=float(auto.mean()), risk=float((ao & is_exc).sum() / n) if n else 0.0))
    return out
