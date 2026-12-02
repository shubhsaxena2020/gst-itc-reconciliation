"""gst_recon Part 4-5: cleaning, baselines order, candidate recall, feature matrix without missing values."""
import pandas as pd

from gst_recon import baselines as BL, clean, config as C, evaluate as E, features, gen
from gstrecon.gstin import correct_single_error


def test_gstin_repair_only_to_a_supplier_present_in_gstr2b():
    d = gen.generate(C.SELF_TEST_SEED)
    good = d["gstr2b"]["gstin"].iloc[0]
    bad = good[:5] + ("0" if good[5] != "0" else "1") + good[6:]
    r = clean.clean_gstins(pd.Series([bad, good]), {good})
    assert r.gstin_c.tolist() == [good, good] and r.gstin_repaired.tolist() == [True, False]
    assert not clean.clean_gstins(pd.Series([bad]), set()).gstin_repaired.iloc[0]  # unknown supplier: not repaired
    assert good in correct_single_error(bad)


def test_invoice_normalisation_strips_fy_tokens_and_leading_zeros():
    assert clean.norm_inv("INV/2025-26/0123") == "INV123"
    assert clean.norm_inv("TI/0671/25-26") == "TI671"
    assert clean.serial("INV123") == 123


def test_baselines_order_and_candidate_recall_on_easy_data():
    d = gen.generate(C.SELF_TEST_SEED, dict(HARD=dict(credit_debit=False, grouped=False, reused_numbers=False)))
    B, G = clean.prepare(d["books"], d["gstr2b"]); T = E.true_links(d)
    f = features.build(B, G)  # asserts no missing values
    assert len(T & set(zip(f.i, f.j))) / len(T) > 0.99
    r = [E.link_metrics(m, T)["recall"] for m in (BL.m0_exact(B, G), BL.m1_rules(B, G), BL.m2_fuzzy(B, G))]
    assert r[0] < r[1] < r[2]
