"""Robustness study (scripts/robustness_cv.py): the generator's perturbation profiles leave the benchmark untouched and
move what they claim to move."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import robustness_cv as rob  # noqa: E402
from gstrecon.generate import make_case  # noqa: E402


def test_no_profile_and_empty_profile_give_the_benchmark_month():
    a, b = make_case("x", 950_001, "high"), make_case("x", 950_001, "high", profile={})
    assert a.pr.equals(b.pr) and a.b2b.equals(b.b2b)


def test_profiles_move_what_they_claim():
    s = rob.seed0("base", rob.SMOKE_SEED)
    base = [make_case("b", s + k, "high") for k in range(4)]
    kw = dict(rob.SCENARIOS)
    late = [make_case("l", s + k, "high", **kw["late_filers"][1]) for k in range(4)]
    seas = [make_case("s", s + k, "high", **kw["seasonal"][1]) for k in range(4)]
    share = lambda cs, kind: sum((c.pr.kind == kind).sum() for c in cs) / sum(len(c.pr) for c in cs)  # noqa: E731
    assert share(late, "timing") > 3 * share(base, "timing")
    assert sum(len(c.pr) for c in seas) > 1.8 * sum(len(c.pr) for c in base)
    assert len({i for i, _ in rob.SCENARIOS.values()}) == len(rob.SCENARIOS) and rob.BASE == 15_000_000
