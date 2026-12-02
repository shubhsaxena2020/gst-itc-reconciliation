"""Model creation and training (study protocol, Part 6): HGB pair scorer (plain and rupee-weighted), tuning on the
tuning seed by average precision, Hungarian one-to-one assignment per supplier, many-to-one subset matching; and the
calibrators of Part 7."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config as C
from .features import FEATURES


# ---------------------------------------------------------------- assignment (6.4)
def hungarian(i: np.ndarray, j: np.ndarray, p: np.ndarray, group: np.ndarray, floor: float = 1e-6) -> pd.DataFrame:
    """One-to-one links per group (supplier) maximising sum log P; a row may stay unlinked (cost 0) and a pair is used
    only if it beats staying unlinked against the floor. Returns DataFrame(i, j, p)."""
    out = []
    df = pd.DataFrame(dict(i=i, j=j, p=p, g=group))
    for _, d in df.groupby("g", sort=True):
        rows, ri = np.unique(d["i"].to_numpy(), return_inverse=True)
        cols, ci = np.unique(d["j"].to_numpy(), return_inverse=True)
        gain = np.log(np.clip(d["p"].to_numpy(), 1e-6, 1.0)) - np.log(floor)
        cost = np.full((len(rows), len(cols) + len(rows)), 1e9)
        cost[np.arange(len(rows)), len(cols) + np.arange(len(rows))] = 0.0
        cost[ri, ci] = -gain
        r, c = linear_sum_assignment(cost)
        ok = (c < len(cols)) & (cost[r, c] < 0)
        pm = dict(zip(zip(d["i"], d["j"]), d["p"]))
        out += [(rows[a], cols[b], pm[(rows[a], cols[b])]) for a, b in zip(r[ok], c[ok])]
    return pd.DataFrame(out, columns=["i", "j", "p"]).astype({"i": int, "j": int})


# ---------------------------------------------------------------- many-to-one (6.5)
def subset_groups(B: pd.DataFrame, G: pd.DataFrame, free_b: np.ndarray, free_g: np.ndarray,
                  tol: float = C.TOLERANCE_RS) -> list[tuple[list[int], list[int]]]:
    """After the one-to-one pass: for each supplier, find a subset (2..SUBSET_MAX rows, within SUBSET_WINDOW_DAYS) of
    unmatched books rows whose summed taxable value and tax equal one unmatched 2B row within tolerance, and the reverse
    (several 2B rows summing to one books row). Greedy, deterministic, each row used once. Returns [(books, 2b)]."""
    found = []
    fb = B.loc[free_b]; fg = G.loc[free_g]
    for g, gb in fb.groupby("gstin_c", sort=True):
        gg = fg[fg["gstin_c"] == g]
        if gg.empty:
            continue
        used = {"b": set(), "g": set()}
        for many, one, rev in ((gb, gg, False), (gg, gb, True)):
            mk, ok_ = ("g", "b") if rev else ("b", "g")
            many = many.sort_values(["date", "taxable"])
            for jo, ro in one.sort_values("date").iterrows():
                if jo in used[ok_]:
                    continue
                pool = [k for k in many.index if k not in used[mk] and abs((many.at[k, "date"] - ro["date"]).days) <= C.SUBSET_WINDOW_DAYS]
                if len(pool) > 24:  # keep the search small (24 choose 4 = 10,626): nearest 24 by date
                    pool = sorted(pool, key=lambda k: abs((many.at[k, "date"] - ro["date"]).days))[:24]
                hit = None
                for size in range(2, C.SUBSET_MAX + 1):
                    if len(pool) < size:
                        break
                    for comb in combinations(pool, size):
                        if (abs(sum(many.at[k, "taxable"] for k in comb) - ro["taxable"]) <= tol
                                and abs(sum(many.at[k, "tax"] for k in comb) - ro["tax"]) <= tol):
                            hit = comb; break
                    if hit:
                        break
                if hit:
                    used[mk].update(hit); used[ok_].add(jo)
                    found.append(([jo], list(hit)) if rev else (list(hit), [jo]))
    return found


# ---------------------------------------------------------------- scorer (6.1-6.3)
def make_hgb(params: dict | None = None, seed: int = C.MODEL_SEED) -> HistGradientBoostingClassifier:
    p = dict(C.HGB_BASE, **(params or {}))
    return HistGradientBoostingClassifier(random_state=seed, **p)


def rupee_weights(tax_at_stake: np.ndarray) -> np.ndarray:
    """w = 1 + min(tax / median(tax), WEIGHT_CAP) (protocol 6.3)."""
    t = np.abs(np.asarray(tax_at_stake, float))
    med = np.median(t[t > 0]) if (t > 0).any() else 1.0
    return 1.0 + np.minimum(t / med, C.WEIGHT_CAP)


def tune(Xtr: np.ndarray, ytr: np.ndarray, Xtu: np.ndarray, ytu: np.ndarray, seed: int = C.MODEL_SEED,
         trials: int = C.TUNE_TRIALS, weight: np.ndarray | None = None) -> dict:
    """Tune learning rate, depth, iterations and regularisation: fit on the TRAIN seed, score average precision on the
    TUNING seed only (protocol 6.2). The protocol's base settings are trial 0."""
    import optuna
    from sklearn.metrics import average_precision_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def obj(t):
        p = dict(learning_rate=t.suggest_float("learning_rate", 0.02, 0.3, log=True),
                 max_depth=t.suggest_int("max_depth", 3, 10), max_iter=t.suggest_int("max_iter", 100, 600),
                 l2_regularization=t.suggest_float("l2_regularization", 1e-3, 10.0, log=True))
        clf = make_hgb(p, seed).fit(Xtr, ytr, sample_weight=weight)
        return float(average_precision_score(ytu, clf.predict_proba(Xtu)[:, 1]))
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.enqueue_trial(dict(learning_rate=C.HGB_BASE["learning_rate"], max_depth=C.HGB_BASE["max_depth"],
                          max_iter=C.HGB_BASE["max_iter"], l2_regularization=C.HGB_BASE["l2_regularization"]))
    st.optimize(obj, n_trials=trials)
    return dict(params=st.best_params, average_precision=float(st.best_value),
                base_average_precision=float(st.trials[0].value), trials=len(st.trials))


def link(B: pd.DataFrame, G: pd.DataFrame, f: pd.DataFrame, p: np.ndarray, tau: float = 0.5,
         grouped: bool = True) -> pd.DataFrame:
    """Hungarian one-to-one per supplier (pairs with p >= tau), then many-to-one / one-to-many subset matching on the
    rows left unmatched (flagged grouped). Returns DataFrame(i, j, p, grouped)."""
    keep = p >= tau
    grp = B["gstin_c"].to_numpy()[f["i"].to_numpy()[keep]]
    L = hungarian(f["i"].to_numpy()[keep], f["j"].to_numpy()[keep], p[keep], grp, floor=tau)
    L["grouped"] = 0
    if grouped:
        fb = np.setdiff1d(np.arange(len(B)), L["i"].to_numpy()); fg = np.setdiff1d(np.arange(len(G)), L["j"].to_numpy())
        rows = [(i, j) for bs, gs in subset_groups(B, G, fb, fg) for i in bs for j in gs]
        if rows:
            L = pd.concat([L, pd.DataFrame(dict(i=[r[0] for r in rows], j=[r[1] for r in rows], p=np.nan, grouped=1))],
                          ignore_index=True)
    return L


def fit(feats: pd.DataFrame, y: np.ndarray, params: dict, weight: np.ndarray | None = None,
        seed: int = C.MODEL_SEED) -> HistGradientBoostingClassifier:
    return make_hgb(params, seed).fit(feats[FEATURES].to_numpy(float), y, sample_weight=weight)


# ---------------------------------------------------------------- calibration (Part 7)
class Calibrated:
    """Isotonic (protocol's preference) or Platt, fitted on the CALIBRATION seeds' scores only."""

    def __init__(self, kind: str = C.CALIBRATOR):
        self.kind = kind

    def fit(self, s: np.ndarray, y: np.ndarray) -> "Calibrated":
        if self.kind == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s, y)
        else:
            from sklearn.linear_model import LogisticRegression
            z = np.log(np.clip(s, 1e-7, 1 - 1e-7) / (1 - np.clip(s, 1e-7, 1 - 1e-7)))
            self.m = LogisticRegression(C=1e6).fit(z[:, None], y)
        return self

    def __call__(self, s: np.ndarray) -> np.ndarray:
        if self.kind == "isotonic":
            return self.m.predict(s)
        z = np.log(np.clip(s, 1e-7, 1 - 1e-7) / (1 - np.clip(s, 1e-7, 1 - 1e-7)))
        return self.m.predict_proba(z[:, None])[:, 1]
