"""The sweep path (gstrecon.experiment.run / run_shift / main) on a tiny configuration: output schema, and that test
months never reach anything that chooses the policy (scorer training, threshold grid, certification)."""
import json
import sys

import numpy as np
import pytest

import gstrecon.experiment as ex

TINY = dict(n_train=3, n_cal=2, n_test=2, n_grid=1)


def _spy(monkeypatch):
    """Record the month ids seen by scorer fitting, grid construction and certification."""
    seen = {"fit": set(), "grid": set(), "certify": set()}
    fit, grid_from, certify = ex.PairScorer.fit, ex.RiskLayer.grid_from, ex.RiskLayer.certify

    def fit_spy(self, feats):
        seen["fit"] |= set(feats["case"].unique()); return fit(self, feats)

    def grid_spy(self, pr, a, raw):
        seen["grid"] |= set(pr["case"].unique()); return grid_from(self, pr, a, raw)

    def certify_spy(self, cal_pr, cal_a, cal_raw, alpha):
        seen["certify"] |= set(cal_pr["case"].unique()); return certify(self, cal_pr, cal_a, cal_raw, alpha)
    monkeypatch.setattr(ex.PairScorer, "fit", fit_spy)
    monkeypatch.setattr(ex.RiskLayer, "grid_from", grid_spy)
    monkeypatch.setattr(ex.RiskLayer, "certify", certify_spy)
    return seen


@pytest.mark.slow
def test_sweep_schema_and_test_months_never_reach_selection(monkeypatch):
    seen = _spy(monkeypatch)
    res = ex.run("medium", 0, **TINY)
    assert {"noise", "seed", "n_train_pairs", "methods", "calibration", "risk_coverage", "stage_contribution",
            "noise_tag_counts", "seconds"} <= set(res) and "_rows" not in res
    base = {"exact_key", "rule_based", "fuzzy", "fellegi_sunter", "ml_argmax", "ml_fixed_0.99", "abl_no_assignment",
            "abl_value_no_calibration", "abl_no_norm_features", "abl_no_context_features"}
    assert base | {f"ours_a{a}" for a in ex.ALPHAS} | {f"ours_value_a{a}" for a in ex.ALPHAS} <= set(res["methods"])
    for m in res["methods"].values():
        assert 0 <= m["automation"] <= 1 and 0 <= m["fcr"] <= 1
    n_gen = sum(res["stage_contribution"].values())
    assert n_gen > 0 and set(res["calibration"]) == {"brier_raw", "brier_platt", "ece_raw", "ece_platt"}
    # policy choices only ever see training (tr), grid (gr) and calibration (ca) months
    assert seen["fit"] and all(c.startswith("tr") for c in seen["fit"])
    assert seen["grid"] and all(c.startswith("gr") for c in seen["grid"])
    assert seen["certify"] and all(c.startswith("ca") for c in seen["certify"])


@pytest.mark.slow
def test_swapping_the_test_months_changes_no_threshold(monkeypatch):
    """Same training, calibration and grid months, different test months: every certified threshold is identical."""
    real = ex.make_cases
    r1 = ex.run("high", 1, light=True, **TINY)
    monkeypatch.setattr(ex, "make_cases", lambda p, n, s, noise: real(p, n, s + 77_777 if p == "te" else s, noise))
    r2 = ex.run("high", 1, light=True, **TINY)
    th = lambda r: {k: v["threshold"] for k, v in r["methods"].items() if "threshold" in v}  # noqa: E731
    assert th(r1) and th(r1) == th(r2)
    assert r1["methods"]["exact_key"] != r2["methods"]["exact_key"]  # the test months really did change


@pytest.mark.slow
def test_shift_run_and_command_line(tmp_path, monkeypatch, capsys):
    res = ex.run_shift(0, **TINY)
    assert {f"stale_a{a}" for a in ex.ALPHAS} | {f"recert_a{a}" for a in ex.ALPHAS} | {"rule_based", "fuzzy"} <= set(res["methods"])
    assert all(np.isfinite(v["automation"]) for v in res["methods"].values())
    # main(): both modes write their JSON (tiny sizes via a wrapped run / run_shift)
    monkeypatch.setattr(ex, "run", lambda noise, seed, light=False: dict(seconds=0.0, methods={"x": dict(automation=0.5, fcr=0.0)}))
    monkeypatch.setattr(ex, "run_shift", lambda seed: dict(methods={"y": dict(automation=0.4, fcr=0.01)}))
    for argv, name in [(["--noise", "low", "--seed", "3", "--light"], "low_s03.json"), (["--shift", "--seed", "2"], "shift_s02.json")]:
        monkeypatch.setattr(sys, "argv", ["experiment", "--out", str(tmp_path)] + argv)
        ex.main()
        assert json.loads((tmp_path / name).read_text())["methods"]
    assert "automation_fcr" in capsys.readouterr().out


def test_expected_calibration_error_bounds():
    p = np.array([0.1, 0.9, 0.9, 0.1]); y = np.array([0.0, 1.0, 1.0, 0.0])
    assert ex._ece(p, y) == pytest.approx(0.1) and ex._ece(np.ones(3), np.ones(3)) == 0.0
