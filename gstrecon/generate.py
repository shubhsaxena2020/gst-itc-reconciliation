"""Structured synthetic benchmark for GSTR-2B vs purchase-register reconciliation.

One *case* = one buyer GSTIN and one monthly return period. For each case we
simulate what suppliers actually issued, what reached the buyer's GSTR-2B
(after supplier-side filing behaviour), and what the buyer's accountant keyed
into the purchase register (PR), with benign data-entry noise and genuine
discrepancies.

Ground truth is attached to every PR row:
    true_2b      index of the GSTR-2B row this PR row may be cleared against, or -1
                 (-1 = no clean counterpart: the row must be referred for review)
    kind         why: 'match' | 'value_mismatch' | 'missing' | 'timing' |
                 'duplicate' | 'consolidated' | 'split' | 'wrong_gstin_party'
    noise        comma-separated benign noise applied to a 'match' row

Rates follow the post-22-September-2025 GST structure (5% and 18% slabs plus a
40% slab for specified goods). Values are in rupees.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .gstin import STATE_CODES, make_gstin, random_pan

RATES = [5, 18, 40]
RATE_P = [0.36, 0.59, 0.05]

# Invoice-number templates real suppliers use; {n} is the running number.
TEMPLATES = [
    "INV/{fy}/{n:04d}", "INV-{n:05d}", "{n}", "GST/{fy}/{n:03d}", "A{n:04d}",
    "TI/{n:04d}/{fy}", "{pfx}{n:06d}", "BL-{fy}-{n:04d}", "{n:05d}/{fy}",
]

NOISE_LEVELS = {
    # probability that a genuine match row receives each kind of benign noise
    "low":    dict(fmt=0.15, typo=0.03, round=0.10, date=0.05, gstin_typo=0.01, swap=0.01),
    "medium": dict(fmt=0.35, typo=0.10, round=0.25, date=0.15, gstin_typo=0.03, swap=0.03),
    "high":   dict(fmt=0.60, typo=0.22, round=0.45, date=0.30, gstin_typo=0.07, swap=0.06),
}

# share of PR rows that are genuine discrepancies, by kind (held fixed across noise levels)
DISCREPANCY_P = dict(value_mismatch=0.045, missing=0.035, timing=0.025, duplicate=0.012,
                     consolidated=0.008, split=0.008, wrong_gstin_party=0.007)


@dataclass
class Supplier:
    gstin: str
    template: str
    prefix: str
    next_no: int
    inter_state: bool
    recurring: bool
    volume: float
    amount_scale: float


@dataclass
class Case:
    case_id: str
    buyer_gstin: str
    period: tuple[int, int]
    pr: pd.DataFrame
    b2b: pd.DataFrame
    meta: dict = field(default_factory=dict)


def _fy(year: int, month: int) -> str:
    start = year if month >= 4 else year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def _fmt_invno(sup: Supplier, n: int, fy: str) -> str:
    return sup.template.format(n=n, fy=fy, pfx=sup.prefix)


def _tax_split(taxable: float, rate: int, inter: bool) -> tuple[float, float, float]:
    tax = round(taxable * rate / 100.0, 2)
    if inter:
        return tax, 0.0, 0.0
    half = round(tax / 2, 2)
    return 0.0, half, round(tax - half, 2)


# ---------------------------------------------------------------- benign noise
def _reformat(invno: str, rng: random.Random) -> str:
    """Accountant re-keys the number in a different but equivalent format."""
    ops = [
        lambda s: s.replace("/", "-"),
        lambda s: s.replace("-", "/"),
        lambda s: s.replace("/", "").replace("-", ""),
        lambda s: s.lower(),
        lambda s: s.lstrip("0") or "0",
        lambda s: " ".join(s.split("/")),
        lambda s: "#" + s,
    ]
    out = invno
    for op in rng.sample(ops, k=rng.choice([1, 1, 2])):
        out = op(out)
    # drop the fiscal-year token sometimes (common when keying from memory)
    if rng.random() < 0.25:
        for tok in [t for t in invno.replace("-", "/").split("/") if len(t) == 7 and t[4] == "-"] or []:
            out = out.replace(tok, "")
    return out.strip(" /-") or invno


def _typo(s: str, rng: random.Random) -> str:
    if len(s) < 2:
        return s
    digit_pos = [k for k, ch in enumerate(s) if ch.isdigit()]
    if digit_pos and rng.random() < 0.5:
        # hand-keying errors concentrate on the trailing digits of the running number
        i = rng.choice(digit_pos[-2:])
        return s[:i] + rng.choice([d for d in "0123456789" if d != s[i]]) + s[i + 1:]
    i = rng.randrange(len(s))
    confusions = {"0": "O", "O": "0", "1": "I", "I": "1", "5": "S", "S": "5", "8": "B", "B": "8"}
    r = rng.random()
    if r < 0.35 and s[i] in confusions:
        return s[:i] + confusions[s[i]] + s[i + 1:]
    if r < 0.65 and i < len(s) - 1:  # transposition
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    if r < 0.85:  # substitution of a digit
        return s[:i] + rng.choice("0123456789") + s[i + 1:]
    return s[:i] + s[i + 1:]  # deletion


def _gstin_typo(g: str, rng: random.Random) -> str:
    i = rng.randrange(2, 14)
    pool = "0123456789" if g[i].isdigit() else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    c = rng.choice([x for x in pool if x != g[i]])
    return g[:i] + c + g[i + 1:]


# ---------------------------------------------------------------- generator
def make_case(case_id: str, seed: int, noise: str = "medium", n_suppliers: int | None = None,
              year: int = 2025, month: int = 11, disc_scale: float = 1.0, profile: dict | None = None) -> Case:
    """profile (robustness study only; None = the benchmark): perturbed generator assumptions, keys
    noise (dict overriding NOISE_LEVELS[noise]), n_sup (lo, hi), vol (mu, sigma) and vol_mult (documents per supplier),
    recurring (share of recurring suppliers), late_sup (share of suppliers that file late) with late_doc (share of a
    late filer's documents missing from this month's GSTR-2B, booked as 'timing'). Without a profile every random draw
    is the same as before, so every existing month is unchanged."""
    pf = profile or {}
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    nz = dict(NOISE_LEVELS[noise], **pf.get("noise", {}))
    buyer_state = rng.choice(list(STATE_CODES))
    buyer = make_gstin(rng, buyer_state, random_pan(rng, "C"))
    fy = _fy(year, month)
    n_sup = n_suppliers or rng.randint(*pf.get("n_sup", (35, 90)))
    vol_mu, vol_sd = pf.get("vol", (1.6, 0.8))

    suppliers: list[Supplier] = []
    for k in range(n_sup):
        state = buyer_state if rng.random() < 0.55 else rng.choice(list(STATE_CODES))
        tpl = rng.choice(TEMPLATES)
        suppliers.append(Supplier(
            gstin=make_gstin(rng, state), template=tpl,
            prefix=rng.choice(["", "S", "KNP", "MH", "X"]),
            next_no=rng.randint(1, 4000), inter_state=(state != buyer_state),
            recurring=rng.random() < pf.get("recurring", 0.35), volume=float(nrng.lognormal(vol_mu, vol_sd)),
            amount_scale=float(nrng.lognormal(10.2, 1.1))))
    # a sister-company supplier sharing a PAN (same legal entity, other state)
    # creates realistic near-duplicate GSTINs
    if n_sup > 5:
        base = suppliers[0]
        other_state = rng.choice([s for s in STATE_CODES if s != base.gstin[:2]])
        twin_pan = base.gstin[2:12]
        suppliers.append(Supplier(make_gstin(rng, other_state, twin_pan), base.template, base.prefix,
                                  base.next_no + 500, other_state != buyer_state, base.recurring,
                                  base.volume, base.amount_scale))

    first = date(year, month, 1)
    last = (date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1))
    span = (last - first).days

    late = set()  # late filers (profile only; own random stream, so the benchmark's draws are untouched)
    if pf.get("late_sup", 0) > 0:
        lrng = random.Random(seed * 7919 + 17)
        late = {s.gstin for s in suppliers if lrng.random() < pf["late_sup"]}
    issued = []  # every document a supplier issued to this buyer in the period
    for sup in suppliers:
        n_docs = max(1, int(nrng.poisson(sup.volume * pf.get("vol_mult", 1.0))))
        rec_amt = round(sup.amount_scale, -2) if sup.recurring else None
        rate = rng.choices(RATES, RATE_P)[0]
        for _ in range(n_docs):
            sup.next_no += rng.choice([1, 1, 1, 2, 3])
            d = first + timedelta(days=rng.randint(0, span))
            if sup.recurring and rng.random() < 0.8:
                taxable = rec_amt  # identical amounts every time: the sibling trap
            else:
                taxable = round(float(nrng.lognormal(np.log(sup.amount_scale), 0.6)), 2)
                rate = rng.choices(RATES, RATE_P)[0]
            doc = rng.choices(["INV", "CRN", "DBN"], [0.93, 0.05, 0.02])[0]
            sign = -1 if doc == "CRN" else 1
            igst, cgst, sgst = _tax_split(taxable, rate, sup.inter_state)
            issued.append(dict(supplier_gstin=sup.gstin, inv_no=_fmt_invno(sup, sup.next_no, fy),
                               inv_date=d, doc_type=doc, rate=rate, taxable=sign * taxable,
                               igst=sign * igst, cgst=sign * cgst, sgst=sign * sgst, _sup=sup))

    rng.shuffle(issued)
    b2b_rows, pr_rows = [], []

    def add_b2b(doc, **over):
        row = {k: v for k, v in doc.items() if not k.startswith("_")}
        row.update(over)
        b2b_rows.append(row)
        return len(b2b_rows) - 1

    def add_pr(doc, true_2b, kind, noise_tags="", **over):
        row = {k: v for k, v in doc.items() if not k.startswith("_")}
        row.update(over)
        row.update(true_2b=true_2b, kind=kind, noise=noise_tags)
        pr_rows.append(row)

    kinds = list(DISCREPANCY_P) + ["match"]
    dp = list(DISCREPANCY_P.values()) if disc_scale == 1.0 else [v * disc_scale for v in DISCREPANCY_P.values()]
    probs = dp + [1 - sum(dp)]  # disc_scale multiplies every genuine-discrepancy rate (robustness study)
    i = 0
    while i < len(issued):
        doc = issued[i]
        kind = rng.choices(kinds, probs)[0]
        if late and doc["supplier_gstin"] in late and kind == "match" and lrng.random() < pf.get("late_doc", 0.7):
            kind = "timing"  # the late filer's invoice reaches a later month's GSTR-2B
        if kind == "match":
            j = add_b2b(doc)
            over, tags = {}, []
            inv = doc["inv_no"]
            if rng.random() < nz["fmt"]:
                inv = _reformat(inv, rng); tags.append("fmt")
            if rng.random() < nz["typo"]:
                inv = _typo(inv, rng); tags.append("typo")
            over["inv_no"] = inv
            if rng.random() < nz["round"]:
                d = rng.choice([-1, -0.5, 0.5, 1])
                over["taxable"] = round(doc["taxable"] + d, 2); tags.append("round")
            if rng.random() < nz["date"]:
                over["inv_date"] = doc["inv_date"] + timedelta(days=rng.choice([-3, -2, -1, 1, 2, 5])); tags.append("date")
            if rng.random() < nz["swap"] and doc["inv_date"].day <= 12 and doc["inv_date"].day != doc["inv_date"].month:
                dd = doc["inv_date"]
                try:
                    over["inv_date"] = date(dd.year, dd.day, dd.month); tags.append("dmswap")
                except ValueError:
                    pass
            if rng.random() < nz["gstin_typo"]:
                over["supplier_gstin"] = _gstin_typo(doc["supplier_gstin"], rng); tags.append("gstin_typo")
            add_pr(doc, j, "match", ",".join(tags), **over)
        elif kind == "value_mismatch":
            # supplier reported a different taxable value or rate. Half are blatant
            # (wrong by 10% or more), half are subtle: a few rupees to 3% off (freight,
            # discount or round-off not reflected) or only the rate differs - these sit
            # close to benign rounding noise and are the hard cases.
            if rng.random() < 0.5:
                factor = rng.choice([0.5, 0.8, 0.9, 1.1, 1.25, 2.0, 10.0, 0.1])
                t2 = round(doc["taxable"] * factor, 2)
                rate2 = doc["rate"] if rng.random() < 0.6 else rng.choice([r for r in RATES if r != doc["rate"]])
            elif rng.random() < 0.7:
                delta = rng.uniform(2.0, max(3.0, 0.03 * abs(doc["taxable"])))
                t2 = round(doc["taxable"] + rng.choice([-1, 1]) * delta, 2)
                rate2 = doc["rate"]
            else:
                t2 = doc["taxable"]
                rate2 = rng.choice([r for r in RATES if r != doc["rate"]])
            ig, cg, sg = _tax_split(abs(t2), rate2, doc["_sup"].inter_state)
            s = -1 if doc["taxable"] < 0 else 1
            j = add_b2b(doc, taxable=t2, rate=rate2, igst=s * ig, cgst=s * cg, sgst=s * sg)
            add_pr(doc, -1, "value_mismatch", counterpart=j)
        elif kind in ("missing", "timing", "wrong_gstin_party"):
            # supplier did not report it to this buyer for this period
            add_pr(doc, -1, kind)
        elif kind == "duplicate":
            j = add_b2b(doc)
            # booked twice: the copies are indistinguishable, so either may be cleared
            # against the 2B row; the one-to-one constraint forces the other to review
            add_pr(doc, j, "match")
            add_pr(doc, j, "duplicate")
        elif kind == "consolidated" and i + 1 < len(issued) and issued[i + 1]["supplier_gstin"] == doc["supplier_gstin"]:
            nxt = issued[i + 1]
            add_b2b(doc); add_b2b(nxt)
            tot = round(doc["taxable"] + nxt["taxable"], 2)
            ig, cg, sg = _tax_split(abs(tot), doc["rate"], doc["_sup"].inter_state)
            add_pr(doc, -1, "consolidated", taxable=tot, igst=ig, cgst=cg, sgst=sg)
            i += 1
        elif kind == "split":
            j = add_b2b(doc)
            part = round(doc["taxable"] * rng.uniform(0.3, 0.7), 2)
            for t in (part, round(doc["taxable"] - part, 2)):
                ig, cg, sg = _tax_split(abs(t), doc["rate"], doc["_sup"].inter_state)
                add_pr(doc, -1, "split", taxable=t, igst=ig, cgst=cg, sgst=sg, counterpart=j)
        else:  # consolidated without a neighbour -> plain match
            j = add_b2b(doc)
            add_pr(doc, j, "match")
        i += 1

    # 2B-only entries: supplier reported, buyer never booked (unclaimed ITC). They come
    # mostly from recurring suppliers, with adjacent numbers and identical amounts, so
    # they are near-indistinguishable siblings of booked invoices: the main source of
    # false clearances in practice.
    weights = [3.0 if s.recurring else 1.0 for s in suppliers]
    chosen = rng.choices(range(len(suppliers)), weights=weights, k=max(1, n_sup // 4))
    picked = [suppliers[k] for k in sorted(set(chosen))]  # deterministic order (no id()-keyed dict)
    for sup in picked:
        for _ in range(rng.randint(1, 3)):
            sup.next_no += rng.choice([1, 1, 2])
            taxable = round(sup.amount_scale, -2) if sup.recurring else round(float(nrng.lognormal(np.log(sup.amount_scale), 0.6)), 2)
            rate = rng.choices(RATES, RATE_P)[0]
            ig, cg, sg = _tax_split(taxable, rate, sup.inter_state)
            b2b_rows.append(dict(supplier_gstin=sup.gstin, inv_no=_fmt_invno(sup, sup.next_no, fy),
                                 inv_date=first + timedelta(days=rng.randint(0, span)), doc_type="INV",
                                 rate=rate, taxable=taxable, igst=ig, cgst=cg, sgst=sg))

    b2b = pd.DataFrame(b2b_rows)
    pr = pd.DataFrame(pr_rows)
    if "counterpart" not in pr:
        pr["counterpart"] = -1
    pr["counterpart"] = pr["counterpart"].fillna(-1).astype(int)
    # shuffle 2B and remap ground-truth indices
    perm = list(range(len(b2b))); rng.shuffle(perm)
    inv = {old: new for new, old in enumerate(perm)}
    b2b = b2b.iloc[perm].reset_index(drop=True)
    pr["true_2b"] = pr["true_2b"].map(lambda x: inv.get(x, -1) if x >= 0 else -1)
    pr["counterpart"] = pr["counterpart"].map(lambda x: inv.get(x, -1) if x >= 0 else -1)
    pr = pr.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    for df in (pr, b2b):
        df["itc"] = (df["igst"] + df["cgst"] + df["sgst"]).round(2)
        df["total"] = (df["taxable"] + df["itc"]).round(2)
    return Case(case_id, buyer, (year, month), pr, b2b, meta=dict(noise=noise, seed=seed, n_suppliers=len(suppliers)))


def make_cases(prefix: str, n: int, seed0: int, noise: str, disc_scale: float = 1.0) -> list[Case]:
    return [make_case(f"{prefix}{k:03d}", seed0 + k, noise, disc_scale=disc_scale) for k in range(n)]
