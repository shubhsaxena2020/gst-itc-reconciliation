"""Looks 14/15 (scripts/looks_c1c3.py): the start rule in RiskLayer.certify and the pre-registered decision logic."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gstrecon.experiment as ex  # noqa: E402
import looks_c1c3 as lk  # noqa: E402


def _layer(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    pr = pd.DataFrame(dict(true_2b=np.arange(n), itc=np.ones(n)))
    a = np.arange(n); a[rng.random(n) < 0.002] = -2  # a few wrong pairs (index never equals true_2b)
    raw = np.clip(rng.random(n) * 0.2 + 0.8 - 0.5 * (a < 0), 0, 1)
    layer = ex.RiskLayer(pr, np.where(a < 0, 0, a), raw, calibrate=False).grid_from(pr, a, raw)
    return pr, a, raw, layer


def test_default_start_rule_is_the_shipped_one():
    pr, a, raw, layer = _layer()
    for al in (0.01, 0.001):
        assert layer.certify(pr, a, raw, al) == layer.certify(pr, a, raw, al, start_factor=1.5, start_cap=None)


def test_capped_start_never_starts_beyond_the_cap_unless_the_shipped_rule_does():
    pr, a, raw, layer = _layer()
    layer.certify(pr, a, raw, 0.001, **lk.CAP)
    need = np.log(ex.DELTA) / np.log(1 - 0.001); n = int(np.isfinite(layer.conf(pr, a, raw)).sum())
    first_cov = min(max(0.30, min(3 * need / n, max(0.7, 1.5 * need / n))), 1.0)
    assert np.isclose(layer.grid[0], np.quantile(layer.grid_conf[np.isfinite(layer.grid_conf)], 1 - first_cov))


def _fake(look, gain, n=40, fcr=0.0005, test_delta=0.0):
    rng = np.random.default_rng(1)
    ref, cand = list(lk.LOOKS[look]["arms"])
    out = []
    for s in range(n):
        base = 0.8 + rng.normal(0, 0.02)
        cv = {ref: {"0.001": dict(automation=base, fcr=fcr, over=0.1), "0.01": dict(automation=0.86, fcr=0.002, over=0.0)},
              cand: {"0.001": dict(automation=base + gain + rng.normal(0, 0.01), fcr=fcr, over=0.11),
                     "0.01": dict(automation=0.86, fcr=0.002, over=0.0)}}
        t = lambda auto: {str(al): dict(automation=auto, fcr=0.0004, false_clear=2, cleared=5000, certified=True)  # noqa: E731
                          for al in lk.TEST_ALPHAS}
        out.append(dict(seed=s, cv=cv, cv20=cv, test={ref: t(0.83), cand: t(0.83 + test_delta)}))
    return out


def test_decision_passes_a_clear_gain_and_applies_the_no_harm_veto():
    d = lk.decide(_fake(14, 0.03), 14)
    assert d["passes_rule"] and d["no_harm"] and d["adopt"] and d["bar"] == 0.05 / 14
    d = lk.decide(_fake(14, 0.03, test_delta=-0.001), 14)  # held-out automation lower: vetoed
    assert d["passes_rule"] and not d["no_harm"] and not d["adopt"]


def test_decision_rejects_no_gain_and_an_ineligible_candidate():
    assert not lk.decide(_fake(14, 0.0), 14)["passes_rule"]
    assert not lk.decide(_fake(15, 0.03, fcr=0.002), 15)["passes_rule"]  # CV FCR above the 0.1% target
