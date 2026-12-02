"""gst_recon Parts 8-9: Clopper-Pearson bound, fixed-sequence stop, status classifier on the true links."""
import numpy as np
from scipy.stats import binom

from gst_recon import classify as CL, clean, config as C, gen, risk as R


def test_ucb_is_the_clopper_pearson_bound():
    for k, n in ((0, 300), (2, 500), (10, 1000)):
        u = R.ucb(k, n, 0.05)
        assert abs(binom.cdf(k, n, u) - 0.05) < 1e-6  # P(X <= k | n, ucb) = delta
    assert R.ucb(0, 0, 0.05) == 1.0 and R.ucb(5, 5, 0.05) == 1.0


def test_fixed_sequence_stops_at_the_first_failure():
    rng = np.random.default_rng(0)
    conf = rng.random(20000); pred_ok = np.ones(20000, bool)
    is_exc = (conf < 0.7) & (rng.random(20000) < 0.2)  # exceptions only below 0.7
    r = R.choose_threshold(conf, pred_ok, is_exc, 0.01)
    assert r["certified"] and r["last"]["ucb"] > 0.01  # it stopped because a bound exceeded alpha
    t = r["threshold"]; n = (conf >= t).sum(); k = ((conf >= t) & is_exc).sum()
    assert R.ucb(int(k), int(n), C.DELTA) <= 0.01  # the kept threshold's own bound holds


def test_classifier_reproduces_true_statuses_from_true_links():
    d = gen.generate(C.SELF_TEST_SEED)
    B, G = clean.prepare(d["books"], d["gstr2b"])
    sb, sg = CL.classify(B, G, CL.true_links_frame(d))
    tb, tg = CL.true_statuses(d)
    assert (sb == tb).mean() > 0.99 and (sg == tg).mean() == 1.0
