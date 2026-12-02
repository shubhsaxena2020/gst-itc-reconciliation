"""scripts/realbench.py: label-free candidates and features, split sizes, exact-key baseline, start rule."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import realbench as rb  # noqa: E402


def _toy(tmp_path, n=40, seed=0):
    rng = np.random.default_rng(seed)
    d = tmp_path / "Abt-Buy"; d.mkdir(parents=True, exist_ok=True)
    names = [f"brand{k % 7} model x{100 + k}{'abc'[k % 3]} widget" for k in range(n)]
    abt = pd.DataFrame(dict(id=range(n), name=names, description=["desc " + x for x in names],
                            price=[f"${10 + k}.99" for k in range(n)]))
    buy = pd.DataFrame(dict(id=range(1000, 1000 + n), name=[x.upper().replace("widget", "wdgt") for x in names],
                            description=names, manufacturer=[f"brand{k % 7}" for k in range(n)],
                            price=[10.99 + k + rng.normal(0, 0.1) for k in range(n)]))
    perm = rng.permutation(n)
    m = pd.DataFrame(dict(idAbt=range(n), idBuy=1000 + perm))  # a scrambled answer key: features must not notice
    abt.to_csv(d / "Abt.csv", index=False); buy.to_csv(d / "Buy.csv", index=False)
    m.to_csv(d / "abt_buy_perfectMapping.csv", index=False)
    return tmp_path


def test_candidates_and_features_never_use_the_answer_key(tmp_path):
    raw = _toy(tmp_path)
    D1 = rb.load("abt_buy", raw); C1 = rb.candidates(D1); X1 = rb.features(D1, C1)
    m = pd.read_csv(raw / "Abt-Buy" / "abt_buy_perfectMapping.csv")
    m["idBuy"] = m["idBuy"].sample(frac=1, random_state=3).to_numpy()
    m.to_csv(raw / "Abt-Buy" / "abt_buy_perfectMapping.csv", index=False)
    D2 = rb.load("abt_buy", raw); C2 = rb.candidates(D2); X2 = rb.features(D2, C2)
    assert D1["truth"] != D2["truth"]
    pd.testing.assert_frame_equal(C1, C2); pd.testing.assert_frame_equal(X1, X2)


def test_splits_partition_the_left_records():
    S = rb.split(1000, 7)
    allr = np.concatenate(list(S.values()))
    assert sorted(allr) == list(range(1000))
    assert [len(S[k]) for k in ("train", "grid", "cal", "test")] == [400, 100, 250, 250]


def test_exact_key_needs_a_unique_title_on_both_sides(tmp_path):
    raw = _toy(tmp_path, n=10)
    D = rb.load("abt_buy", raw)
    D["L"].loc[0, "title"] = D["R"].loc[3, "title"] = "same"
    D["L"].loc[1, "title"] = D["R"].loc[4, "title"] = D["R"].loc[5, "title"] = "twice"
    e = rb.exact_title(D)
    assert e[0] == 3 and e[1] == -1


def test_start_rule_tests_the_zero_error_minimum_first():
    rng = np.random.default_rng(0)
    conf = rng.random(2000); wrong = np.zeros(2000, bool)
    lam = rb.certify(conf, wrong, conf, 0.01)
    need = np.log(rb.DELTA) / np.log(1 - 0.01)
    assert np.isfinite(lam) and (conf >= lam).sum() >= need


def test_grouped_split_keeps_each_component_in_one_split():
    import itertools
    g = np.repeat(np.arange(300), np.random.default_rng(0).integers(1, 8, 300))
    S = rb.split_groups(g, 1)
    assert sorted(np.concatenate(list(S.values())).tolist()) == list(range(len(g)))
    assert all(not (set(g[S[a]]) & set(g[S[b]])) for a, b in itertools.combinations(S, 2))


def _os_toy(tmp_path, judge):
    d = tmp_path / "OpenSanctions"; d.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, j in enumerate(judge):
        rows.append(dict(judgement=j, l_id=f"a{k}", l_schema="Company", l_name=f"Acme Trading {k} Ltd", l_alias="",
                         l_country="in", l_ids=f"registrationNumber:U{k:05d}", l_inc_date="2001-01-01", l_address="",
                         r_id=f"b{k // 2}", r_schema="Company", r_name=f"ACME TRADING {k} LIMITED", r_alias="", r_country="in",
                         r_ids=f"registrationNumber:U{k:05d}" if k % 3 else "", r_inc_date="2001", r_address=""))
    pd.DataFrame(rows).to_csv(d / "os_pairs.csv", index=False)
    return tmp_path


def test_opensanctions_features_ignore_the_judgement_and_components_link_shared_entities(tmp_path):
    D1 = rb.load_os(_os_toy(tmp_path / "x", ["positive", "negative"] * 6))
    D2 = rb.load_os(_os_toy(tmp_path / "y", ["negative", "positive"] * 6))
    pd.testing.assert_frame_equal(D1["X"], D2["X"])
    assert D1["truth"] != D2["truth"]
    lcl, rcl = D1["clusters"]
    S = rb.split_clusters(lcl, rcl, 0)
    for a in S:  # no cluster in two splits
        for b in S:
            if a < b:
                ca = set(lcl[S[a]]) | set(rcl[S[a]]); cb = set(lcl[S[b]]) | set(rcl[S[b]])
                assert not (ca & cb)
