"""Reproducibility package (REPRODUCE.md): the seed registry finds no overlap of held-out months between studies and
does catch a planted one; every script and results folder named in REPRODUCE.md exists."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import seed_registry as R  # noqa: E402


def test_no_held_out_seed_range_overlaps_another_study():
    assert R.overlaps() == []


def test_registry_catches_a_planted_overlap(monkeypatch):
    real = R.studies

    def planted():
        S = real()
        lo = S["confirm"]["ranges"][0][1]  # a confirm training month reused as another study's test month
        S["planted"] = dict(script="-", results="-", ranges=[("test", lo, lo)])
        return S
    monkeypatch.setattr(R, "studies", planted)
    assert any("planted" in (a[0], b[0]) for a, b in R.overlaps())


def test_registry_matches_the_scripts_constants():
    import confirm, hgb50, hgb_v2  # noqa: E401
    S = R.studies()
    for name, mod in [("confirm", confirm), ("hgb50", hgb50), ("hgb_v2", hgb_v2)]:
        tests = [r for r in S[name]["ranges"] if r[0] == "test"]
        assert len(tests) == len(mod.CFG["seeds"]) and tests[0][1] == mod.CFG["base"] + 600


def test_every_script_and_results_path_in_reproduce_md_exists():
    text = (ROOT / "REPRODUCE.md").read_text(encoding="utf-8")
    paths = set(re.findall(r"`((?:scripts|results|models|demo|tests|data|gstrecon)/[^`*\s]*)`", text))
    missing = [p for p in sorted(paths) if "*" not in p and not (ROOT / p.rstrip("/")).exists()
               and p.rstrip("/") != "results/hgb_v2"]  # written when the running study finishes
    assert not missing, missing
