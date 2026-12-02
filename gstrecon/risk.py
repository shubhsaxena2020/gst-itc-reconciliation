"""Calibration and risk control for clearance decisions.

A clearance is *false* when a PR row is cleared against any GSTR-2B row other
than its genuine counterpart (including rows that have no genuine counterpart).

Risk control follows the Learn-then-Test recipe (Angelopoulos et al., 2021):
for a fixed, data-independent grid of thresholds ordered from strict to lenient,
test H0: FCR(lambda) > alpha with an exact binomial (Clopper-Pearson-type) p-value
on a held-out calibration set, and walk the grid in fixed sequence, stopping at
the first threshold whose null cannot be rejected at level delta. The selected
threshold satisfies P(FCR <= alpha) >= 1 - delta for exchangeable new data.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class Calibrator:
    """Platt scaling: logistic map from the raw score of an assigned pair to
    P(clearing it is correct). Smooth and strictly monotone, so it keeps the
    ordering of the raw scores (no ties), unlike isotonic regression.

    It is fitted on OUT-OF-FOLD scores of the training cases, so it never sees
    the calibration set that the risk test uses.
    """

    def __init__(self):
        self.lr = LogisticRegression(C=1e6, max_iter=1000)

    def fit(self, raw: np.ndarray, correct: np.ndarray) -> "Calibrator":
        y = correct.astype(int)
        self.const = None
        if len(np.unique(y)) < 2:  # degenerate: no errors (or no successes) to learn from
            self.const = float(y.mean()) if len(y) else 0.0
            return self
        self.lr.fit(_logit(raw).reshape(-1, 1), y)
        return self

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        if self.const is not None:
            return np.clip(raw, 0, 1)
        return self.lr.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]


class IsotonicCalibrator(Calibrator):
    """Isotonic regression from raw score to P(correct): monotone but piecewise constant, so it can create ties
    (the coverage grid and the fixed-sequence test handle them). Same interface as the Platt calibrator."""

    def fit(self, raw: np.ndarray, correct: np.ndarray) -> "IsotonicCalibrator":
        from sklearn.isotonic import IsotonicRegression
        y = correct.astype(int)
        self.const = None
        if len(np.unique(y)) < 2:
            self.const = float(y.mean()) if len(y) else 0.0
            return self
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, y)
        return self

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        if self.const is not None:
            return np.clip(raw, 0, 1)
        return self.iso.predict(raw)


class BetaCalibrator(Calibrator):
    """Beta calibration (Kull et al., 2017): logistic map on [ln p, -ln(1-p)], so Platt is the special case a = b.
    Coefficients are kept >= 0 (a negative one is dropped and the map refitted), so the map stays monotone."""

    def fit(self, raw: np.ndarray, correct: np.ndarray) -> "BetaCalibrator":
        y = correct.astype(int)
        self.const = None
        if len(np.unique(y)) < 2:
            self.const = float(y.mean()) if len(y) else 0.0
            return self
        X = self._x(raw)
        self.cols, self.const_p = [0, 1], None
        self.lr.fit(X, y)
        neg = [c for c, w in zip(self.cols, self.lr.coef_[0]) if w < 0]
        if neg:
            self.cols = [c for c in self.cols if c not in neg]
            if self.cols:
                self.lr.fit(X[:, self.cols], y)
            if not self.cols or self.lr.coef_[0][0] < 0:  # no increasing map fits: constant (still monotone)
                self.const_p = float(y.mean())
        return self

    @staticmethod
    def _x(raw):
        p = np.clip(raw, 1e-7, 1 - 1e-7)
        return np.column_stack([np.log(p), -np.log(1 - p)])

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        if self.const is not None:
            return np.clip(raw, 0, 1)
        if self.const_p is not None:
            return np.full(len(raw), self.const_p)
        return self.lr.predict_proba(self._x(raw)[:, self.cols])[:, 1]


def make_calibrator(kind: str = "platt") -> Calibrator:
    return {"platt": Calibrator, "isotonic": IsotonicCalibrator, "beta": BetaCalibrator}[kind]()


def coverage_grid(conf_train: np.ndarray, start: float = 0.30, stop: float = 1.0, step: float = 0.0025) -> np.ndarray:
    """Data-independent (w.r.t. the calibration set) threshold grid: confidence
    levels at which a given share of TRAINING rows would be cleared, ordered from
    strict (low coverage) to lenient. Starting at 30% coverage keeps every tested
    threshold backed by enough calibration rows to be testable."""
    covs = np.clip(np.arange(start, stop + 1e-9, step), 0.0, 1.0)
    conf_train = conf_train[np.isfinite(conf_train)]
    return np.quantile(conf_train, np.clip(1 - covs, 0.0, 1.0))


def binom_pvalue(k: int, n: int, alpha: float) -> float:
    """p-value for H0: risk > alpha given k false clearances out of n (exact binomial)."""
    if n == 0:
        return 1.0
    return float(binom.cdf(k, n, alpha))


def ltt_threshold(score: np.ndarray, false: np.ndarray, alpha: float, delta: float = 0.1,
                  grid: np.ndarray | None = None) -> float:
    """Smallest threshold (largest automation) whose FCR is certified <= alpha.

    score: higher = more confident the clearance is correct (only rows that have an
    assigned candidate). false: 1 if clearing that row would be a false clearance.
    Returns +inf if no threshold can be certified (then nothing is cleared).
    """
    if grid is None:
        grid = np.linspace(1.0, 0.0, 2001)
    order = np.argsort(-score)
    s_sorted, f_sorted = score[order], false[order]
    cum_false = np.cumsum(f_sorted)
    chosen = np.inf
    for lam in grid:  # strict -> lenient, fixed sequence
        n = int(np.searchsorted(-s_sorted, -lam, side="right"))
        if n == 0:
            continue
        k = int(cum_false[n - 1])
        if binom_pvalue(k, n, alpha) <= delta:
            chosen = lam
        else:
            break
    return chosen
