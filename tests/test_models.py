"""Every candidate scorer family on a tiny real sample: fit/predict shapes, probability output, seeding, the Optuna search
spaces and the Scorer wrapper. Families whose library is missing are skipped with the reason (optional dependencies)."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from gstrecon.features import FEATURES, build
from gstrecon.generate import make_case
from gstrecon.models import FAMILIES, HGB_CURRENT, Scorer, make_clf, scorer_factory, suggest

LIB = {"lgbm": "lightgbm", "xgb": "xgboost", "cat": "catboost"}
# small but non-trivial settings so each family fits in well under a second on a few hundred rows
FAST = {"hgb": dict(max_iter=30), "lgbm": dict(n_estimators=30), "xgb": dict(n_estimators=30), "cat": dict(iterations=30),
        "lr": {}, "mlp": dict(hidden="16")}


def _needs(fam):
    lib = LIB.get(fam)
    return pytest.mark.skipif(lib is not None and importlib.util.find_spec(lib) is None, reason=f"{lib} not installed")


@pytest.fixture(scope="module")
def sample():
    """About 600 candidate pairs from one generated month: positives and negatives, real feature distributions."""
    _, _, f = build(make_case("mdl", 31_337, "medium"))
    pos, neg = f[f.y == 1], f[f.y == 0]
    s = pd.concat([pos.sample(min(len(pos), 200), random_state=0), neg.sample(min(len(neg), 400), random_state=0)])
    return s.sample(frac=1.0, random_state=1).reset_index(drop=True)


def _params(fam):
    p = dict(FAST[fam])
    if fam == "hgb":  # hgb's max_iter is fixed inside make_clf; use the configured params only
        return dict(HGB_CURRENT)
    return p


@pytest.mark.parametrize("fam", [pytest.param(f, marks=_needs(f)) for f in FAMILIES])
def test_family_fits_predicts_probabilities_and_is_seeded(fam, sample):
    X, y = sample[FEATURES].to_numpy(float), sample["y"].to_numpy()
    p1 = make_clf(fam, _params(fam), 7).fit(X, y).predict_proba(X)
    assert p1.shape == (len(X), 2) and np.all((p1 >= 0) & (p1 <= 1)) and np.allclose(p1.sum(1), 1)
    p2 = make_clf(fam, _params(fam), 7).fit(X, y).predict_proba(X)
    assert np.array_equal(p1, p2)                          # same seed, same data -> identical probabilities
    auc_like = p1[y == 1, 1].mean() - p1[y == 0, 1].mean()
    assert auc_like > 0.5                                  # it learned something real from the sample


@pytest.mark.parametrize("fam", [pytest.param(f, marks=_needs(f)) for f in FAMILIES])
def test_search_space_builds_a_valid_model(fam, sample):
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
    params = suggest(fam, trial)
    assert params and all(v is not None for v in params.values())
    if fam in ("lgbm", "xgb"):
        params["n_estimators"] = 20
    if fam == "cat":
        params["iterations"] = 20
    X, y = sample[FEATURES].to_numpy(float), sample["y"].to_numpy()
    assert make_clf(fam, params, 0).fit(X, y).predict_proba(X[:5]).shape == (5, 2)


@pytest.mark.parametrize("fam", [pytest.param(f, marks=_needs(f)) for f in FAMILIES])
def test_scorer_wrapper_returns_1d_float_scores(fam, sample):
    sc = scorer_factory(fam, _params(fam))(seed=3).fit(sample)
    s = sc.predict(sample)
    assert s.dtype == float and s.shape == (len(sample),) and ((s >= 0) & (s <= 1)).all()
    assert sc.predict(sample.iloc[:0]).shape == (0,)
    assert isinstance(sc, Scorer) and sc.family == fam


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        make_clf("svm", {}, 0)
    optuna = pytest.importorskip("optuna")
    with pytest.raises(ValueError):
        suggest("svm", optuna.create_study().ask())


def test_mlp_hidden_layers_parse():
    clf = make_clf("mlp", dict(hidden="64-32"), 0)
    assert clf[-1].hidden_layer_sizes == (64, 32)


def test_monotone_constraints_cover_known_features_and_hold(sample):
    """Every constrained name is a real feature; the fitted model's score never falls as an up-feature rises."""
    from gstrecon.models import MONO_DOWN, MONO_UP, monotone_cst
    assert set(MONO_UP + MONO_DOWN) <= set(FEATURES) and not set(MONO_UP) & set(MONO_DOWN)
    cst = monotone_cst(FEATURES)
    assert sum(c != 0 for c in cst) == len(MONO_UP) + len(MONO_DOWN)
    sc = scorer_factory("hgb", dict(HGB_CURRENT, monotonic_cst=cst))(seed=0).fit(sample)
    X = sample.iloc[:200].copy()
    lo, hi = X.copy(), X.copy()
    lo["inv_sim"], hi["inv_sim"] = 0.0, 1.0
    assert np.all(sc.predict(hi) >= sc.predict(lo) - 1e-12)
    lo, hi = X.copy(), X.copy()
    lo["taxable_reldiff"], hi["taxable_reldiff"] = 0.0, 5.0
    assert np.all(sc.predict(lo) >= sc.predict(hi) - 1e-12)


def test_beta_calibrator_is_monotone_and_probabilistic():
    from gstrecon.risk import make_calibrator
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.01, 0.99, 4000); y = (rng.uniform(size=raw.size) < raw ** 2).astype(int)
    cb = make_calibrator("beta").fit(raw, y)
    grid = np.linspace(0.0, 1.0, 501); p = cb(grid)
    assert np.all((p >= 0) & (p <= 1)) and np.all(np.diff(p) >= -1e-12)
    # a decreasing relation would need a negative coefficient: those are dropped, so the map is still non-decreasing
    p2 = make_calibrator("beta").fit(raw, 1 - y)(grid)
    assert np.all(np.diff(p2) >= -1e-12)


def test_hgb_wide_search_space_builds_and_fits(sample):
    """The hgb_v2 study's wider HGB space (feature bagging, early stopping, depth) gives a valid, seeded model."""
    optuna = pytest.importorskip("optuna")  # a development dependency (requirements.txt), absent from the model environment
    trial = optuna.trial.FixedTrial(dict(learning_rate=0.1, max_leaf_nodes=8, l2_regularization=0.1, min_samples_leaf=20,
                                         max_features=0.5, max_depth="4", max_iter=200, n_iter_no_change=10,
                                         validation_fraction=0.15))
    params = suggest("hgb_wide", trial)
    assert params["max_depth"] == 4 and params["max_features"] == 0.5
    X, y = sample[FEATURES].to_numpy(float), sample["y"].to_numpy()
    p1 = make_clf("hgb_wide", params, 3).fit(X, y).predict_proba(X)[:, 1]
    p2 = make_clf("hgb_wide", params, 3).fit(X, y).predict_proba(X)[:, 1]
    assert np.array_equal(p1, p2) and ((p1 >= 0) & (p1 <= 1)).all()
