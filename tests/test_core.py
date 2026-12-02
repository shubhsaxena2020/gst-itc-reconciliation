import random

import numpy as np

from gstrecon.gstin import correct_single_error, is_valid, make_gstin
from gstrecon.normalize import digits_key, norm_invno
from gstrecon.generate import make_case
from gstrecon.features import build
from gstrecon.risk import ltt_threshold, coverage_grid
from gstrecon.evaluate import metrics


def test_gstin_checksum_known_examples():
    assert is_valid("27AAPFU0939F1ZV")
    assert is_valid("29AAGCB7383J1Z4")
    assert not is_valid("27AAPFU0939F1ZX")


def test_generated_gstins_valid_and_single_typo_recoverable():
    rng = random.Random(1)
    for _ in range(50):
        g = make_gstin(rng, "09")
        assert is_valid(g)
        i = rng.randrange(2, 14)
        bad = g[:i] + ("1" if g[i] != "1" else "2") + g[i + 1:]
        if not is_valid(bad):
            assert g in correct_single_error(bad)


def test_invoice_normalisation():
    assert norm_invno("INV/2025-26/0123") == norm_invno("inv-2025-26-123")
    assert norm_invno("TI/0671/2025-26") == norm_invno("#TI 0671")
    assert digits_key("A0104") == digits_key("AO104")
    assert norm_invno("INV-00125") != norm_invno("INV-00126")


def test_generator_ground_truth_consistent():
    c = make_case("t", 5, "high")
    pr, b = c.pr, c.b2b
    m = pr[pr.true_2b >= 0]
    assert (m.true_2b < len(b)).all()
    # cleared pairs refer to the same document number in the supplier's own series
    clean = m[m.noise == ""]
    assert (b.loc[clean.true_2b, "inv_no"].values == clean.inv_no.values).all()
    assert (pr.kind == "value_mismatch").sum() + (pr.kind == "missing").sum() > 0


def test_candidate_recall_is_complete():
    c = make_case("t", 9, "high")
    pr, b, f = build(c)
    genuine = set(pr.index[pr.true_2b >= 0])
    assert set(f.loc[f.y == 1, "i"]) == genuine


def test_ltt_controls_false_clearance_rate():
    """Simulation: across many calibration draws, the certified threshold's true
    false-clearance rate exceeds alpha in at most about delta of the draws."""
    rng = np.random.default_rng(0)
    alpha, delta, n = 0.02, 0.1, 3000

    def draw(m):
        s = rng.uniform(0, 1, m)
        p_false = 0.15 * (1 - s) ** 3  # errors concentrate at low confidence
        return s, (rng.uniform(0, 1, m) < p_false).astype(int)

    grid = coverage_grid(draw(20000)[0])
    big_s, big_f = draw(400_000)
    violations = 0
    trials = 200
    for _ in range(trials):
        s, f = draw(n)
        lam = ltt_threshold(s, f, alpha, delta, grid)
        sel = big_s >= lam
        true_fcr = big_f[sel].mean() if sel.any() else 0.0
        violations += true_fcr > alpha
    assert violations / trials <= delta + 0.05


def test_grid_must_be_on_the_deployed_scorers_scale():
    """Regression (2026-11-27): a grid built from scores on a different scale (out-of-fold models) can start
    above every calibration score, so the fixed sequence first meets a near-empty threshold, fails, and
    certifies nothing. A grid from an unlabelled batch scored by the same model starts at ~30% coverage."""
    rng = np.random.default_rng(1)
    s = rng.uniform(0, 1, 5000); f = (rng.uniform(0, 1, 5000) < 0.002 * (1 - s)).astype(int)
    shifted = coverage_grid(np.clip(rng.uniform(0, 1, 5000) * 0.02 + 0.9995, 0, 1))  # wrong scale, all > max(s)
    assert not np.isfinite(ltt_threshold(s, f, 0.01, 0.1, np.r_[shifted, 0.99995 * s.max()]))
    same = coverage_grid(rng.uniform(0, 1, 5000))
    assert (s >= same[0]).mean() > 0.25 and np.isfinite(ltt_threshold(s, f, 0.01, 0.1, same))


def test_metrics_duplicates_and_false_clearance():
    import pandas as pd
    pr = pd.DataFrame(dict(true_2b=[0, 0, -1, 1], kind=["match", "duplicate", "missing", "match"],
                           itc=[10.0, 10.0, 5.0, 7.0], case=["a"] * 4))
    m = metrics(pr, np.array([0, -1, 1, -1]), np.array([True, False, True, False]))
    assert m["cleared"] == 2 and m["false_clear"] == 1
    assert abs(m["recall"] - 0.5) < 1e-9


def test_read_ledger_column_synonyms(tmp_path):
    import pandas as pd
    from gstrecon.reconcile import read_ledger
    f = tmp_path / "pr.csv"
    pd.DataFrame({"Vendor_GSTIN": ["27AAPFU0939F1ZV"], "Invoice_Number": ["INV-1"], "Invoice_Date": ["2026-04-02"],
                  "Taxable_Value": [1000.0], "Tax_Amount": [180.0]}).to_csv(f, index=False)
    d = read_ledger(str(f))
    assert list(d.supplier_gstin) == ["27AAPFU0939F1ZV"] and d.itc.iloc[0] == 180.0 and d.rate.iloc[0] == 18


def test_read_ledger_portal_style_headers_and_indian_dates(tmp_path):
    """Headers as the GST portal labels them (spaces, rupee sign, State/UT) and dd-mm-yyyy dates."""
    import pandas as pd
    from gstrecon.reconcile import read_ledger
    f = tmp_path / "b2b.csv"
    pd.DataFrame({"GSTIN of supplier": ["27AAPFU0939F1ZV"], "Invoice number": ["INV-1"], "Invoice Date": ["05-04-2025"],
                  "Taxable Value (₹)": [1000.0], "Integrated Tax(₹)": [0.0], "Central Tax(₹)": [90.0],
                  "State/UT Tax(₹)": [90.0]}).to_csv(f, index=False)
    d = read_ledger(str(f))
    assert str(d.inv_date.iloc[0]) == "2025-04-05"  # 5 April, not 4 May
    assert d.itc.iloc[0] == 180.0 and d.rate.iloc[0] == 18 and d.cgst.iloc[0] == 90.0


def test_anonymise_preserves_structure(tmp_path):
    """Real GSTINs replaced by valid synthetic ones; state, shared PAN and single-character typos preserved; names dropped."""
    import pandas as pd
    from gstrecon.anonymise import anonymise_files
    from gstrecon.gstin import correct_single_error, is_valid
    a, b = "27AAPFU0939F1ZV", "29AAPFU0939F1Z" + "?"  # sister registration: same PAN, another state
    from gstrecon.gstin import check_char
    b = b[:14] + check_char(b[:14])
    typo = a[:5] + ("Q" if a[5] != "Q" else "R") + a[6:]  # one mistyped PAN character -> invalid
    assert is_valid(a) and is_valid(b) and not is_valid(typo)
    pr = tmp_path / "pr.csv"; b2b = tmp_path / "b2b.csv"
    pd.DataFrame({"Vendor Name": ["Acme", "Acme Kar", "Acme"], "GSTIN of supplier": [a, b, typo],
                  "Invoice number": ["1", "2", "3"]}).to_csv(pr, index=False)
    pd.DataFrame({"Trade/Legal name": ["Acme"], "GSTIN of supplier": [a], "Invoice number": ["1"]}).to_csv(b2b, index=False)
    out = anonymise_files(str(pr), str(b2b), str(tmp_path / "anon"), key="test-key")
    P = pd.read_csv(out["pr"]); B = pd.read_csv(out["b2b"])
    ga, gb, gt = P["GSTIN of supplier"].tolist()
    assert ga == B["GSTIN of supplier"].iloc[0]                     # consistent across files
    assert is_valid(ga) and is_valid(gb) and not is_valid(gt)       # validity preserved
    assert ga != a and gb != b and a not in P.to_csv() + B.to_csv()  # real GSTINs gone
    assert ga[:2] == "27" and gb[:2] == "29" and ga[2:12] == gb[2:12]  # state kept, shared PAN kept
    assert ga in correct_single_error(gt)                           # typo maps to a typo of the mapped GSTIN
    assert "Vendor Name" not in P.columns and "Trade/Legal name" not in B.columns
    again = anonymise_files(str(pr), str(b2b), str(tmp_path / "anon2"), key="test-key")
    assert pd.read_csv(again["pr"]).equals(P)                      # same key -> same mapping (multi-month use)


def test_generator_deterministic_across_processes():
    """Same seed must give byte-identical data in a fresh interpreter (no id()/set-order dependence)."""
    import subprocess, sys
    code = ("import hashlib\nfrom gstrecon.generate import make_case\nh=hashlib.sha256()\n"
            "for s in [3,17]:\n c=make_case('t',s,'high'); h.update(c.pr.to_csv(index=False).encode()); h.update(c.b2b.to_csv(index=False).encode())\n"
            "print(h.hexdigest())")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() for _ in range(2)}
    assert len(outs) == 1 and len(next(iter(outs))) == 64


def test_disc_scale_raises_discrepancy_share_and_default_is_unchanged():
    from gstrecon.generate import make_case
    base = make_case("t", 11, "high")
    same = make_case("t", 11, "high", disc_scale=1.0)
    assert base.pr.equals(same.pr) and base.b2b.equals(same.b2b)
    shares = [(make_case("t", s, "high", disc_scale=k).pr.true_2b < 0).mean() for k in (1.0, 3.0) for s in (11, 12, 13)]
    assert sum(shares[3:]) > 2 * sum(shares[:3])  # tripling the rates at least doubles the share without a partner


def test_dispersion_ratio_flags_clustering():
    import sys, numpy as np, pandas as pd
    sys.path.insert(0, "scripts")
    from sensitivity import dispersion
    n = 200
    case = np.repeat(["a", "b", "c", "d"], n)
    a = np.arange(4 * n); clear = np.ones(4 * n, bool)
    even_truth = a.copy(); even_truth[[5, 205, 405, 605]] = -1          # one error per case: no clustering
    lumpy_truth = a.copy(); lumpy_truth[:4] = -1                         # four errors in one case: clustered
    even = dispersion(pd.DataFrame(dict(case=case, true_2b=even_truth)), a, clear)["ratio"]
    lumpy = dispersion(pd.DataFrame(dict(case=case, true_2b=lumpy_truth)), a, clear)["ratio"]
    assert even < 0.5 and lumpy > 2.5
    assert dispersion(pd.DataFrame(dict(case=case, true_2b=a)), a, clear)["ratio"] is None  # no errors -> undefined


def test_lr_scorer_is_a_drop_in_pair_scorer():
    import sys, numpy as np, pandas as pd
    sys.path.insert(0, "scripts")
    from scorer_compare import LRScorer
    from gstrecon.features import FEATURES
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((400, len(FEATURES))), columns=FEATURES)
    X["y"] = (X[FEATURES[0]] + 0.1 * rng.random(400) > 0.55).astype(int)
    p = LRScorer(0).fit(X).predict(X)
    assert p.shape == (400,) and ((p >= 0) & (p <= 1)).all()
    assert p[X.y == 1].mean() > p[X.y == 0].mean() + 0.3


def test_tuning_helpers_use_training_cases_only_and_configure_scorers():
    import sys, math
    sys.path.insert(0, "scripts")
    import tune
    from gstrecon.experiment import _featurize
    from gstrecon.generate import make_cases
    from gstrecon.matchers import PairScorer
    tr = _featurize(make_cases("tt", 3, 77_000, "low"))
    ll = tune.cv_logloss(tr, "lr", dict(C=1.0), seed=0, folds=3)
    assert math.isfinite(ll) and 0 < ll < 0.7
    cls = tune.scorer_class("hgb", dict(learning_rate=0.12, max_leaf_nodes=15, l2_regularization=0.0))
    s = cls(seed=0)
    assert isinstance(s, PairScorer) and s.clf.learning_rate == 0.12 and s.clf.max_leaf_nodes == 15
    assert len(tune.HGB_GRID) == 27 and tune.HGB_DEFAULT in tune.HGB_GRID and tune.LR_DEFAULT in tune.LR_GRID


def test_ablation_groups_partition_the_feature_set():
    import sys
    sys.path.insert(0, "scripts")
    from group_ablation import GROUPS
    from gstrecon.features import FEATURES
    used = [f for g in GROUPS.values() for f in g]
    assert len(used) == len(set(used)) and set(used) == set(FEATURES)  # every feature in exactly one group


def test_tuning_pipeline_restores_globals_even_on_failure():
    import sys, pytest
    sys.path.insert(0, "scripts")
    import tune
    import gstrecon.experiment as ex
    from gstrecon.matchers import PairScorer

    class Broken(PairScorer):
        def fit(self, feats):
            raise RuntimeError("boom")
    with pytest.raises(Exception):  # any failure inside the pipeline (here: no data)
        tune.pipeline_eval([], [], [], [], 0, Broken)
    assert ex.PairScorer is PairScorer and ex.DELTA == 0.1


def test_isotonic_calibrator_is_monotone_and_bounded():
    import numpy as np
    from gstrecon.risk import make_calibrator
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 2000); y = (rng.uniform(0, 1, 2000) < raw ** 2).astype(int)
    for kind in ("platt", "isotonic"):
        cb = make_calibrator(kind).fit(raw, y)
        grid = np.linspace(0, 1, 101); p = cb(grid)
        assert ((p >= 0) & (p <= 1)).all() and (np.diff(p) >= -1e-12).all(), kind


def test_scorer_wrapper_local_families_and_pickling(tmp_path):
    import joblib, numpy as np, pandas as pd
    from gstrecon.features import FEATURES
    from gstrecon.models import Scorer, scorer_factory, HGB_CURRENT
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((300, len(FEATURES))), columns=FEATURES); X["y"] = (X[FEATURES[0]] > 0.5).astype(int)
    for fam, params in [("hgb", HGB_CURRENT), ("lr", dict(C=1.0)), ("mlp", dict(hidden="32", alpha=1e-4, learning_rate_init=1e-3))]:
        s = Scorer(0, None, fam, params).fit(X)
        p = s.predict(X)
        assert p.shape == (300,) and ((p >= 0) & (p <= 1)).all(), fam
        joblib.dump(s, tmp_path / f"{fam}.joblib")
        assert np.allclose(joblib.load(tmp_path / f"{fam}.joblib").predict(X), p), fam
    assert scorer_factory("lr", dict(C=0.5))(seed=1).params == dict(C=0.5)
    assert len(Scorer().predict(X.iloc[:0])) == 0


def test_e2e_promotion_rule_and_calibration_choice():
    import sys, numpy as np, pandas as pd
    sys.path.insert(0, "scripts")
    import e2e
    def res(cur, win):
        return [dict(current_hgb=dict(cv_logloss=c), families=dict(hgb=dict(cv_logloss=c + 0.001), lgbm=dict(cv_logloss=w)))
                for c, w in zip(cur, win)]
    rng = np.random.default_rng(0)
    cur = 0.004 + rng.normal(0, 1e-4, 10)
    clear_gain = e2e.decide(res(cur, cur - 5e-4), ["hgb", "lgbm"])
    noise_only = e2e.decide(res(cur, cur + rng.normal(0, 3e-4, 10)), ["hgb", "lgbm"])
    assert clear_gain["winner"] == "lgbm" and clear_gain["promote"] and clear_gain["chosen"] == "lgbm"
    assert not noise_only["promote"] and noise_only["chosen"] == "hgb_current"
    # calibration choice: a step-shaped truth favours isotonic over a logistic curve
    n = 4000; raw = rng.uniform(0, 1, n); y = (rng.uniform(0, 1, n) < np.where(raw > 0.5, 0.99, 0.2)).astype(int)
    pr = pd.DataFrame(dict(true_2b=np.where(y == 1, 0, -1), case=np.repeat([f"c{i}" for i in range(8)], n // 8)))
    kind, scores = e2e.choose_calibration(pr, np.zeros(n, int), raw, 0, folds=4)
    assert kind == "isotonic" and scores["isotonic"] < scores["platt"]


def _stub_model(tmp_path):
    """A tiny but real model: trained on 3 small months, certified on 2, saved with its thresholds file."""
    import pandas as pd
    from gstrecon.experiment import RiskLayer, _assign, _concat_pr, _featurize
    from gstrecon.generate import make_cases
    from gstrecon.matchers import PairScorer
    from gstrecon.reconcile import save_model
    tr = _featurize(make_cases("st", 3, 91_000, "low")); ca = _featurize(make_cases("sc", 2, 91_300, "low"))
    sc = PairScorer(seed=0).fit(pd.concat([f for *_, f in tr], ignore_index=True))
    tr_a, tr_raw = _assign(tr, sc); ca_a, ca_raw = _assign(ca, sc)
    layer = RiskLayer(_concat_pr(tr), tr_a, tr_raw).grid_from(_concat_pr(ca), ca_a, ca_raw)
    th = {a: float(layer.certify(_concat_pr(ca), ca_a, ca_raw, a)) for a in (0.05, 0.01)}
    layer.certify(_concat_pr(ca), ca_a, ca_raw, 0.05)
    path = tmp_path / "models" / "recon_model.joblib"
    save_model(dict(scorer=sc, layer=layer, alpha=0.05, delta=0.1, certified_on="stub", thresholds=th), path)
    return path, th


def test_load_model_roundtrip_predictions_and_alpha_switch(tmp_path):
    import json
    from gstrecon.experiment import _assign, _featurize
    from gstrecon.generate import make_cases
    from gstrecon.reconcile import load_model, thresholds_path
    path, th = _stub_model(tmp_path)
    assert json.loads(thresholds_path(path).read_text())["thresholds"].keys() == {"0.01", "0.05"}
    M = load_model(path)
    assert M["alpha"] == 0.05 and M["layer"].lam == th[0.05]
    te = _featurize(make_cases("sv", 1, 91_600, "low"))
    a, raw = _assign(te, M["scorer"])
    assert a.shape == raw.shape == (len(te[0][1]),) and ((raw >= 0) & (raw <= 1)).all()
    M2 = load_model(path, alpha=0.01)
    assert M2["alpha"] == 0.01 and M2["layer"].lam == th[0.01]


def test_load_model_rejects_missing_inconsistent_and_uncertified(tmp_path):
    import json, joblib, pytest
    from gstrecon.reconcile import load_model, thresholds_path
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope.joblib")
    path, th = _stub_model(tmp_path)
    with pytest.raises(ValueError, match="not certified"):
        load_model(path, alpha=0.001)
    tp = thresholds_path(path); d = json.loads(tp.read_text()); d["thresholds"]["0.05"] = 0.123456
    tp.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="model holds"):
        load_model(path)
    joblib.dump({"foo": 1}, tmp_path / "bad.joblib")
    with pytest.raises(ValueError, match="not a reconciliation model"):
        load_model(tmp_path / "bad.joblib")


def test_e2e_model_card_renders(tmp_path):
    import sys
    sys.path.insert(0, "scripts")
    import e2e
    fams = ["hgb", "lgbm"]
    decision = dict(table={f: dict(cv_mean=0.004, cv_sd=0.0003) for f in fams}, current_cv_mean=0.0041, current_cv_sd=0.0003,
                    winner="lgbm", mean_improvement=1e-4, improvement_sd=2e-4, p_value=0.3, promote=False, chosen="hgb_current")
    row = {"0.001": dict(automation=0.83, automation_sd=0.02, fcr=0.0005, certified=10, violations=1, seeds=10)}
    summary = {f: row for f in fams + ["hgb_current"]}
    exp = dict(family="hgb", params={"learning_rate": 0.06}, export_eval=dict(calibration="platt"),
               thresholds={"0.001": 0.99}, versions={"numpy": "2.1.3"})
    (tmp_path / "models").mkdir()
    e2e.model_card(decision, summary, exp, tmp_path)
    card = (tmp_path / "models" / "model_card.md").read_text(encoding="utf-8")
    assert "not promoted" in card and "| lgbm |" in card and "| current HGB |" in card and "10 seeds" in card


def test_residual_error_analysis_runs_on_a_model(tmp_path):
    import sys
    sys.path.insert(0, "scripts")
    import residual_errors
    path, th = _stub_model(tmp_path)
    df, summary = residual_errors.analyse(str(path), 1, 91_900, noise="low")
    assert set(summary) <= {str(a) for a in th}
    if len(df):
        assert {"kind", "pr_inv", "cleared_to", "raw"} <= set(df.columns)
        assert ((df.raw >= 0) & (df.raw <= 1)).all()


def test_kaggle_e2e_kernel_is_private_cpu_and_complete(tmp_path, monkeypatch):
    import sys, json, base64, io, re, zipfile
    sys.path.insert(0, "scripts")
    import kaggle_e2e
    monkeypatch.setattr(kaggle_e2e, "KDIR", tmp_path / "e2e")
    for smoke in (True, False):
        d = kaggle_e2e.build(smoke)
        meta = json.loads((d / "kernel-metadata.json").read_text())
        assert meta["is_private"] and not meta["enable_gpu"] and not meta["enable_tpu"]
        body = (d / meta["code_file"]).read_text()
        assert ("'--smoke'" in body) == smoke
        names = zipfile.ZipFile(io.BytesIO(base64.b64decode(re.search(r'b64decode\("([^"]+)"\)', body).group(1)))).namelist()
        assert "scripts/e2e.py" in names and "gstrecon/models.py" in names and "gstrecon/reconcile.py" in names


def test_kaggle_messier_variant_never_exports_a_model(tmp_path, monkeypatch):
    import sys, json
    sys.path.insert(0, "scripts")
    import kaggle_e2e
    kaggle_e2e.use_variant("messier")
    try:
        monkeypatch.setattr(kaggle_e2e, "KDIR", tmp_path / "m")
        d = kaggle_e2e.build(False, "messier")
        meta = json.loads((d / "kernel-metadata.json").read_text()); body = (d / meta["code_file"]).read_text()
        assert meta["id"].endswith("gst-itc-recon-e2e-messier") and "'--no-export'" in body and "'--disc-scale', '3'" in body
        assert kaggle_e2e.VARIANTS["messier"][3] is False and kaggle_e2e.VARIANTS["main"][3] is True
    finally:
        kaggle_e2e.use_variant("main")


def test_e2e_month_seed_ranges_are_disjoint():
    """Training, calibration, test and grid months never share a generator seed, within or across runs and bases."""
    import sys
    sys.path.insert(0, "scripts")
    import e2e
    seen = {}
    def add(base, seed, cfg, tag):
        b = base + 1000 * seed
        for role, n, off in [("tr", cfg["n_tr"], 0), ("ca", cfg["n_ca"], 300), ("te", cfg["n_te"], 600), ("gr", cfg["n_gr"], 900)]:
            for k in range(n):
                s = b + off + k
                assert s not in seen, (tag, role, s, seen[s])
                seen[s] = (tag, role)
    for sd in e2e.CFG["seeds"]:
        add(e2e.CFG["base"], sd, e2e.CFG, "main")
    for sd in range(5):
        add(2_300_000, sd, dict(e2e.CFG, disc_scale=3.0), "messier")
    add(950_000, 0, dict(e2e.CFG, n_tr=30, n_ca=20, n_te=3, n_gr=10), "export")


def test_e2e_data_flow_invariants(monkeypatch, tmp_path):
    """Tuning/CV and calibration choice see only training months; certification only calibration months; the grid only
    unlabelled months; the test months are touched only for the final evaluation."""
    import pytest
    pytest.importorskip("optuna")  # scripts/e2e.py tunes with optuna, a development dependency
    import sys
    sys.path.insert(0, "scripts")
    import e2e
    import gstrecon.experiment as ex
    seen = {"cv": set(), "calib": set(), "certify": set(), "grid": set()}
    real_cv, real_choose = e2e.cv_logloss, e2e.choose_calibration
    real_certify, real_grid = ex.RiskLayer.certify, ex.RiskLayer.grid_from

    def cv_spy(tr, *a, **k):
        seen["cv"].update(c.case_id[:2] for c, *_ in tr); return real_cv(tr, *a, **k)

    def choose_spy(tr_pr, *a, **k):
        seen["calib"].update(str(x)[:2] for x in tr_pr["case"].unique()); return real_choose(tr_pr, *a, **k)

    def certify_spy(self, cal_pr, *a, **k):
        seen["certify"].update(str(x)[:2] for x in cal_pr["case"].unique()); return real_certify(self, cal_pr, *a, **k)

    def grid_spy(self, pr, *a, **k):
        seen["grid"].update(str(x)[:2] for x in pr["case"].unique()); return real_grid(self, pr, *a, **k)

    monkeypatch.setattr(e2e, "cv_logloss", cv_spy); monkeypatch.setattr(e2e, "choose_calibration", choose_spy)
    monkeypatch.setattr(ex.RiskLayer, "certify", certify_spy); monkeypatch.setattr(ex.RiskLayer, "grid_from", grid_spy)
    cfg = dict(e2e.SMOKE, seeds=[0], trials=1, folds=2, n_tr=4, n_ca=3, n_te=2, n_gr=2, base=93_000)
    res = e2e.run_seed((0, cfg, ["lr"], str(tmp_path)))
    # the deployed threshold: certified on calibration months with a grid from unlabelled months; the selection metric
    # (cv_certified) certifies inside the TRAINING months; test months never reach selection, calibration or certification
    assert seen == {"cv": {"tr"}, "calib": {"tr"}, "certify": {"ca", "tr"}, "grid": {"gr", "tr"}}
    assert "cv_fresh" in res["current_hgb"] and "cv_fresh" in res["families"]["lr"]
    assert set(res["families"]["lr"]["cv_auto"]) == {"0.001", "0.01"}


def test_e2e_cv_is_seeded_and_fresh_split_differs():
    import sys
    sys.path.insert(0, "scripts")
    import e2e
    from gstrecon.experiment import _featurize
    from gstrecon.generate import make_cases
    tr = _featurize(make_cases("tr", 6, 94_000, "high"))
    a = e2e.cv_logloss(tr, "lr", dict(C=1.0), 0, 3)
    assert a == e2e.cv_logloss(tr, "lr", dict(C=1.0), 0, 3)                      # reproducible
    assert a != e2e.cv_logloss(tr, "lr", dict(C=1.0), 0, 3, fold_seed=0 + e2e.FRESH)  # a different month split


def test_rescore_decision_matches_hand_computed_bonferroni():
    """Three candidate families -> Bonferroni level 0.05/3 = 0.0167. Improvements (x1e-3) over 4 seeds, by hand:
    [0.4,0.6,0.5,0.5]: mean 0.5, sd 0.0816, t = 12.25 (3 df), p = 0.0006 -> promote;
    [0.1,0.2,0.5,0.6]: mean 0.35, sd 0.238, t = 2.94, p = 0.030 -> significant at 0.05 but NOT after Bonferroni;
    [0.4,-0.2,0.5,0.1]: mean 0.2, sd 0.316, t = 1.26, p = 0.147 -> no."""
    import sys, numpy as np
    sys.path.insert(0, "scripts")
    import e2e
    cur = np.array([5.0, 5.2, 4.9, 5.1]) * 1e-3

    def runs(d):
        w = cur - np.array(d) * 1e-3
        return [dict(current_hgb=dict(cv_logloss=0.0, cv_fresh=c),
                     families=dict(a=dict(cv_logloss=0.0, cv_fresh=x), b=dict(cv_logloss=0.0, cv_fresh=x + 1e-3),
                                   c=dict(cv_logloss=0.0, cv_fresh=x + 2e-3)))
                for c, x in zip(cur, w)]
    strong = e2e.decide(runs([0.4, 0.6, 0.5, 0.5]), ["a", "b", "c"])
    border = e2e.decide(runs([0.1, 0.2, 0.5, 0.6]), ["a", "b", "c"])
    weak = e2e.decide(runs([0.4, -0.2, 0.5, 0.1]), ["a", "b", "c"])
    assert strong["score"] == "cv_fresh" and abs(strong["level"] - 0.05 / 3) < 1e-12
    assert strong["winner"] == "a" and strong["promote"] and abs(strong["p_value"] - 0.0006) < 0.0002
    assert not border["promote"] and abs(border["p_value"] - 0.030) < 0.002 and border["p_value"] < 0.05
    assert not weak["promote"] and abs(weak["p_value"] - 0.147) < 0.003 and weak["chosen"] == "hgb_current"



def test_decide_automation_rule():
    """Highest CV certified automation among families within target FCR; paired test + Bonferroni vs the current model."""
    import sys
    sys.path.insert(0, "scripts")
    import e2e
    def run(cur, a, b, fcr_b=0.0005):
        mk = lambda au, f: {"0.001": dict(automation=au, fcr=f), "0.01": dict(automation=au + 0.03, fcr=f * 5)}  # noqa: E731
        return dict(current_hgb=dict(cv_auto=mk(cur, 0.0004)), families=dict(a=dict(cv_auto=mk(a, 0.0005)),
                                                                                b=dict(cv_auto=mk(b, fcr_b))))
    cur = [0.80, 0.82, 0.81, 0.79, 0.83]
    clear = e2e.decide_automation([run(c, c + 0.05 + 0.001 * i, c + 0.01) for i, c in enumerate(cur)], ["a", "b"])
    assert clear["winner"] == "a" and clear["promote"] and clear["chosen"] == "a"
    # b clears more but breaks the FCR target in CV -> ineligible; a is no better than current -> keep current
    unsafe = e2e.decide_automation([run(c, c + 0.001 * (-1) ** i, c + 0.1, fcr_b=0.002) for i, c in enumerate(cur)], ["a", "b"])
    assert unsafe["eligible"] == ["a"] and not unsafe["promote"] and unsafe["chosen"] == "hgb_current"


def test_hybrid_combined_certificate():
    """The combined certificate starts from the rule alone: a rule that cannot be certified clears nothing; a good rule
    plus a clean model residual walks to the end of the grid; a noisy residual adds only a little."""
    import numpy as np
    from gstrecon.hybrid import certify_combined
    grid = np.linspace(0.99, 0.5, 50)
    conf = np.linspace(1.0, 0.0, 2000)
    clean = np.zeros(2000, int); noisy = (np.arange(2000) % 20 == 0).astype(int)  # 5% errors everywhere
    assert certify_combined(3000, 30, conf, clean, grid, 0.001) == (False, np.inf)          # rule at 1% error fails 0.1%
    ok, lam = certify_combined(5000, 0, conf, clean, grid, 0.001)
    assert ok and lam == grid[-1]                                                          # clean residual: walk to the end
    ok, lam = certify_combined(5000, 0, conf, noisy, grid, 0.001)
    assert ok and lam >= 0.98            # noisy residual: the rule's clean record absorbs only the first few additions


def test_rule_unique_and_residual_items():
    import pandas as pd
    from gstrecon.hybrid import residual_items, rule_unique
    f = pd.DataFrame(dict(i=[0, 0, 1, 2, 3], j=[0, 1, 1, 2, 2], ok=[1, 0, 1, 1, 1]))
    pr = pd.DataFrame(dict(true_2b=[0, 1, 2, 3]))
    a, clear = rule_unique([(None, pr, None, f)], lambda g: g.ok.to_numpy() == 1)
    assert list(a) == [0, 1, -1, -1] and list(clear) == [True, True, False, False]  # j=2 accepted twice -> ambiguous
    (_, _, _, g), = residual_items([(None, pr, None, f)], a)
    assert set(zip(g.i, g.j)) == {(2, 2), (3, 2)}


def test_extra_features_typo_helpers_and_coverage():
    from gstrecon.features import EXTRA_FEATURES, _tail_diff, _transposed, build
    assert _transposed("INV1243", "INV1234") == 1 and _transposed("INV1234", "INV1234") == 0
    assert _transposed("INV1243", "INV1235") == 0
    assert _tail_diff("A1234", "A1234") == 0 and _tail_diff("A1234", "A1237") == 3 and _tail_diff("A1234", "A9234") == 10
    case = make_case("x", 2_200_600, "high")
    _, _, f = build(case)
    assert set(EXTRA_FEATURES) <= set(f.columns) and not f[EXTRA_FEATURES].isna().any().any()
    # the true partner is usually the closest-dated of its same-amount siblings
    assert f.loc[f.y == 1, "sib_date_rank"].mean() < f.loc[f.y == 0, "sib_date_rank"].mean()


def test_two_stage_never_uses_in_sample_stage1_scores(monkeypatch):
    """Stage-1 scores for a month come from a model that never saw that month; the nested OOF refits everything per fold."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import numpy as np
    import two_stage as TS
    from gstrecon.experiment import _featurize
    from gstrecon.generate import make_cases
    items = _featurize(make_cases("ts", 4, 93_000, "low"))
    seen = []
    real_fit = TS._fit
    def spy(its, feats, seed):
        seen.append((feats is TS.FEATURES, {c.case_id for c, *_ in its}))
        return real_fit(its, feats, seed)
    monkeypatch.setattr(TS, "_fit", spy)
    s1 = TS.s1_crossfit(items, 0, folds=4)
    assert len(seen) == 4 and all(len(ids_) == 3 for _, ids_ in seen)
    for k, (c, *_rest) in enumerate(items):  # each month scored by the one fold model that excluded it
        model_ids = [i for _, i in seen if c.case_id not in i]
        assert len(model_ids) == 1 and np.isfinite(s1[k]).all()
    seen.clear()
    TS.nested_oof_assign(items, 0, folds=2)
    # per outer fold: inner cross-fit (2 stage-1 fits on the 2 inner months, 1 each), full stage 1, stage 2 -> all on inner months only
    for _, used in seen:
        assert len(used) <= 2
    aug = TS.add_s1(items[0][1], items[0][2], items[0][3], s1[0])
    assert set(TS.S1_FEATS) <= set(aug.columns) and (aug.s1_rank_row >= 1).all()
