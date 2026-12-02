"""CV round 5 (scripts/cv_explore_r2.py): the new features only add columns, leave the shipped ones unchanged, and do
not read the labels."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv_explore_r2 as r2  # noqa: E402
from gstrecon.features import FEATURES, build  # noqa: E402
from gstrecon.generate import make_case  # noqa: E402


def test_new_features_add_columns_only_and_ignore_labels():
    case = make_case("t", 11_999_001, "high")
    _, _, f0 = build(case)
    (_, pr, b2b, f), = r2.featurize([case])
    assert len(f) == len(f0) and list(f.columns[: len(f0.columns)]) == list(f0.columns)
    assert np.array_equal(f[FEATURES].to_numpy(float), f0[FEATURES].to_numpy(float), equal_nan=True)
    assert set(r2.NEW) <= set(f.columns) and not f[r2.SUP + r2.INV + r2.AMT].isna().any().any()
    pr2 = pr.assign(true_2b=-1, kind="match")  # labels scrambled: the features must not move
    new = r2.r2_features(pr2, b2b, f0.reset_index(drop=True))
    assert np.array_equal(new.to_numpy(float), f[r2.NEW].to_numpy(float), equal_nan=True)
    assert set(r2.ARMS["all"]) == set(FEATURES + r2.NEW) and r2.BASE == 11_000_000
