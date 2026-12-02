"""gst_recon.gen (study protocol Part 2): the mandatory self-test passes and a seed reproduces byte for byte."""
import subprocess
import sys
from pathlib import Path

import pytest

from gst_recon import config as C, gen

ROOT = Path(__file__).resolve().parents[1]


def test_self_test_passes_default_and_swept_configs():
    for cfg in (None, dict(DISC_SCALE=3.0), dict(DISC_SCALE=0.5),
                dict(HARD=dict(credit_debit=False, grouped=False, reused_numbers=False))):
        r = gen.self_test(gen.generate(C.SELF_TEST_SEED, cfg), cfg)
        assert r["d_gstins_valid"] == C.N_SUPPLIERS


def test_self_test_catches_a_broken_link():
    d = gen.generate(C.SELF_TEST_SEED)
    d["truth_books"].loc[d["truth_books"].true_2b_id != "", "true_2b_id"] = "G99999"
    with pytest.raises(AssertionError, match=r"\(b\)"):
        gen.self_test(d)


def test_same_seed_gives_identical_files_in_a_fresh_process(tmp_path):
    code = ("import sys; from pathlib import Path; from gst_recon import gen; "
            "print(gen.write(gen.generate(int(sys.argv[1])), Path(sys.argv[2])))")
    outs = [subprocess.run([sys.executable, "-c", code, str(C.SELF_TEST_SEED), str(tmp_path / k)], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout for k in ("a", "b")]
    assert outs[0] == outs[1]
    for f in ("books", "gstr2b", "truth_books", "truth_2b"):
        assert (tmp_path / "a" / f"{f}.csv").read_bytes() == (tmp_path / "b" / f"{f}.csv").read_bytes()


def test_ground_truth_is_a_separate_table():
    d = gen.generate(C.SELF_TEST_SEED)
    assert not {"true_2b_id", "true_status", "is_exception"} & set(d["books"].columns)
    assert not {"true_status", "linked_books"} & set(d["gstr2b"].columns)
