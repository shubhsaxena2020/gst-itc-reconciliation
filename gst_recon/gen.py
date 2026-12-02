"""Synthetic generator (study protocol, Part 2.2), built in the protocol's order.

One seed = one buyer's financial year (12 monthly periods) with config.N_SUPPLIERS suppliers:
  1. suppliers: valid GSTIN (real check character), an invoice-number style with sequential serials (or, for the hard
     case, reused / non-sequential numbers), a filing reliability (habitual non-filers), an optional fixed amount;
  2. true invoices across the year, taxable value, tax split as IGST or CGST+SGST; credit and debit notes;
  3. GSTR-2B side: what each supplier reports (non-filers omit most of theirs; some invoices are consolidated);
  4. books (purchase register) side: copies with benign noise, plus amount mismatches, wrong tax head, duplicates,
     never-booked 2B rows;
  5. hard cases: credit/debit notes, many-to-one and one-to-many groups (flagged), reused / non-sequential numbers;
  6. ground truth in SEPARATE tables (truth_books, truth_2b), never given to the model.

Statuses (books): ok, amount_mismatch, tax_head_mismatch, missing_in_2b, duplicate; (2B): ok, missing_in_books.
is_exception = status != ok. A grouped books row links to one 2B row shared with its group (many-to-one); a books
row that consolidates several 2B rows lists them all, ';'-joined (one-to-many). Both are flagged grouped = 1.

Usage: python -m gst_recon.gen --seed 1000 --out data/gst_recon   (writes 4 CSVs per seed, runs the self-test)
"""
from __future__ import annotations

import argparse
import hashlib
import math
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from gstrecon.generate import TEMPLATES, _gstin_typo, _reformat, _tax_split, _typo
from gstrecon.gstin import STATE_CODES, is_valid, make_gstin, random_pan

from . import config as C

COLS = ["row_id", "gstin", "inv_no", "inv_date", "doc_type", "ref_inv_no", "taxable", "igst", "cgst", "sgst", "period"]


def _fy_token(d: date) -> str:
    s = d.year if d.month >= 4 else d.year - 1
    return f"{s}-{str(s + 1)[-2:]}"


def _periods():
    y, m = C.FY_START
    out = []
    for k in range(C.N_PERIODS):
        out.append((y + (m - 1 + k) // 12, (m - 1 + k) % 12 + 1))
    return out


def _month_days(y, m):
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return (nxt - date(y, m, 1)).days


def generate(seed: int, cfg: dict | None = None) -> dict:
    """Returns dict(books, gstr2b, truth_books, truth_2b, meta). cfg overrides config attributes (sweeps)."""
    g = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    g.update(cfg or {})
    hard = dict(C.HARD, **(cfg or {}).get("HARD", {}))
    disc_scale = float((cfg or {}).get("DISC_SCALE", 1.0))
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    states = sorted(STATE_CODES)
    buyer_state = rng.choice(states)

    # 1. suppliers
    sups = []
    for k in range(g["N_SUPPLIERS"]):
        st = buyer_state if rng.random() < 0.6 else rng.choice(states)
        gst = make_gstin(rng, st, random_pan(rng))
        mode = "seq"
        if hard["reused_numbers"]:
            r = rng.random()
            mode = "reused" if r < g["REUSED_SUPPLIER_SHARE"] else ("nonseq" if r < g["REUSED_SUPPLIER_SHARE"] + g["NONSEQ_SUPPLIER_SHARE"] else "seq")
        sups.append(dict(k=k, gstin=gst, inter=st != buyer_state, template=rng.choice(TEMPLATES),
                         prefix=rng.choice(["", "MH", "KA", "DL", "AB", "ZX"]), serial=rng.randint(1, 4000),
                         serial2=0, mode=mode, recurring=rng.random() < g["RECURRING_SHARE"],
                         non_filer=rng.random() < g["NON_FILER_SHARE"],
                         scale=float(nrng.lognormal(10.2, 1.0)), rate=rng.choices(g["RATES"], g["RATE_P"])[0],
                         rate_mix=rng.random() < 0.3, notes=0))
    late = float(g.get("LATE_FILER_SHARE", 0.0))
    if late > 0:  # sensitivity only; a separate stream, so share 0 leaves every other draw (and every file) unchanged
        lrng = random.Random(seed * 7919 + 101)
        for s in sups:
            s["late"] = lrng.random() < late
    for s in sups:
        s["serial2"] = s["serial"]  # second branch of a 'reused' supplier starts at the same serial
        s["fixed"] = round(s["scale"], -2) if s["recurring"] else None
        s["invs"] = []

    def next_no(s, d, doc):
        fy = _fy_token(d)
        if doc in ("CRN", "DBN"):
            s["notes"] += 1
            return f"{'CN' if doc == 'CRN' else 'DN'}/{fy}/{s['notes']:04d}"
        if s["mode"] == "nonseq":
            n = rng.randint(10_000, 999_999)
        elif s["mode"] == "reused":  # two branches, each restarting at 1 every month: serials repeat within weeks
            key = (rng.random() < 0.5, d.year, d.month)
            s.setdefault("monthly", {}); s["monthly"][key] = s["monthly"].get(key, 0) + 1; n = s["monthly"][key]
        else:
            s["serial"] += 1; n = s["serial"]
        return s["template"].format(n=n, fy=fy, pfx=s["prefix"])

    # 2. true invoices across the year
    inv = []
    for (y, m) in _periods():
        for s in sups:
            cnt = int(nrng.poisson(math.exp(float(nrng.normal(g["DOCS_PER_SUPPLIER_MONTH"][0], g["DOCS_PER_SUPPLIER_MONTH"][1])))))
            for _ in range(cnt):
                d = date(y, m, rng.randint(1, _month_days(y, m)))
                doc = rng.choices(list(g["DOC_P"]), list(g["DOC_P"].values()))[0] if hard["credit_debit"] else "INV"
                prev = s["invs"]
                if doc != "INV" and not prev:
                    doc = "INV"
                rate = rng.choices(g["RATES"], g["RATE_P"])[0] if s["rate_mix"] else s["rate"]
                ref = ""
                if doc == "INV":
                    taxable = s["fixed"] if (s["fixed"] and rng.random() < 0.8) else round(float(nrng.lognormal(math.log(s["scale"]), 0.6)), 2)
                else:
                    orig = prev[-min(len(prev), rng.randint(1, 3))]
                    ref = orig["no"]; rate = orig["rate"]
                    frac = rng.uniform(0.05, 0.5)
                    taxable = round(orig["taxable"] * frac, 2) * (-1 if doc == "CRN" else 1)
                ig, cg, sg = _tax_split(abs(taxable), rate, s["inter"])
                sign = -1 if taxable < 0 else 1
                inv.append(dict(sup=s, date=d, doc=doc, no=next_no(s, d, doc), ref=ref, rate=rate, taxable=taxable,
                                igst=sign * ig, cgst=sign * cg, sgst=sign * sg, period=f"{y}-{m:02d}"))
                if doc == "INV":
                    s["invs"].append(inv[-1])
    inv.sort(key=lambda x: (x["date"], x["sup"]["k"], x["no"]))

    # 3. GSTR-2B side (+ grouping), 4. books side
    b2b, books, tb, t2 = [], [], [], []

    def add_2b(x, **over):
        per = x["period"]
        if x["sup"].get("late"):  # a late filer's invoice reaches the next month's GSTR-2B
            y, m = map(int, per.split("-")); per = f"{y + (m == 12)}-{m % 12 + 1:02d}"
        r = dict(gstin=x["sup"]["gstin"], inv_no=x["no"], inv_date=x["date"], doc_type=x["doc"], ref_inv_no=x["ref"],
                 taxable=x["taxable"], igst=x["igst"], cgst=x["cgst"], sgst=x["sgst"], period=per)
        r.update(over); b2b.append(r); t2.append(dict(status="ok", books=[]))
        return len(b2b) - 1

    def add_book(x, true, status, tags="", group="", **over):
        r = dict(gstin=x["sup"]["gstin"], inv_no=x["no"], inv_date=x["date"], doc_type=x["doc"], ref_inv_no=x["ref"],
                 taxable=x["taxable"], igst=x["igst"], cgst=x["cgst"], sgst=x["sgst"], period=x["period"])
        r.update(over); books.append(r)
        tb.append(dict(true=list(true), status=status, tags=tags, group=group))
        for j in true:
            t2[j]["books"].append(len(books) - 1)
        return len(books) - 1

    def noisy(r_idx, rounding=True):
        """Benign noise on a books row (stays within tolerance, so the row stays ok). Grouped rows get no rounding
        noise: summed over up to 4 rows it could exceed the tolerance."""
        r = books[r_idx]; tags = []
        if rng.random() < g["NOISE"]["fmt"]:
            r["inv_no"] = _reformat(r["inv_no"], rng); tags.append("fmt")
        if rng.random() < g["NOISE"]["typo"]:
            r["inv_no"] = _typo(r["inv_no"], rng); tags.append("typo")
        if rng.random() < g["NOISE"]["round"] and rounding:
            dlt = round(rng.uniform(-g["ROUND_MAX"], g["ROUND_MAX"]), 2)
            r["taxable"] = round(r["taxable"] + dlt, 2); tags.append("round")
        if rng.random() < g["NOISE"]["date"]:
            r["inv_date"] = r["inv_date"] + timedelta(days=rng.randint(-g["DATE_SHIFT_DAYS"], g["DATE_SHIFT_DAYS"])); tags.append("date")
        if rng.random() < g["NOISE"]["gstin_typo"]:
            r["gstin"] = _gstin_typo(r["gstin"], rng); tags.append("gstin_typo")
        tb[r_idx]["tags"] = ",".join(tags)

    used = set()
    gid = 0
    if hard["grouped"]:
        by_sup = {}
        for i, x in enumerate(inv):
            if x["doc"] == "INV":
                by_sup.setdefault(x["sup"]["k"], []).append(i)
        n_target = int(round(g["GROUP_SHARE"] * len(inv)))
        cand_sups = sorted(k for k, v in by_sup.items() if len(v) >= 2)
        tries = 0
        while sum(1 for _ in used) < n_target and cand_sups and tries < 10 * n_target:
            tries += 1
            k = rng.choice(cand_sups); idx = [i for i in by_sup[k] if i not in used]
            if len(idx) < 2:
                continue
            a = rng.randrange(len(idx)); size = rng.randint(2, g["GROUP_MAX"])
            grp = [idx[a]] + [i for i in idx[a + 1:] if (inv[i]["date"] - inv[idx[a]]["date"]).days <= g["GROUP_WINDOW_DAYS"]][:size - 1]
            if len(grp) < 2:
                continue
            used.update(grp); gid += 1; xs = [inv[i] for i in grp]
            tot = round(sum(x["taxable"] for x in xs), 2)
            ig, cg, sg = (round(sum(x[t] for x in xs), 2) for t in ("igst", "cgst", "sgst"))
            if rng.random() < 0.5:  # many-to-one: supplier reports one consolidated line; buyer books each invoice
                j = add_2b(xs[-1], inv_no=xs[0]["no"], taxable=tot, igst=ig, cgst=cg, sgst=sg)
                for x in xs:
                    noisy(add_book(x, [j], "ok", group=f"G{gid}"), rounding=False)
            else:                   # one-to-many: supplier reports each invoice; buyer books one consolidated entry
                js = [add_2b(x) for x in xs]
                noisy(add_book(xs[0], js, "ok", group=f"G{gid}", taxable=tot, igst=ig, cgst=cg, sgst=sg), rounding=False)

    D = {k: v * disc_scale for k, v in g["DISCREPANCY"].items()}
    draws = {k: [0, 0] for k in ("missing_random", "never_booked", "duplicate")}  # [hits, trials] for the self-test
    for i, x in enumerate(inv):
        if i in used:
            continue
        nf = x["sup"]["non_filer"] and rng.random() < g["NON_FILER_OMIT"]
        mr = False
        if not nf:
            mr = rng.random() < D["missing_random"]; draws["missing_random"][0] += mr; draws["missing_random"][1] += 1
        if nf or mr:
            noisy(add_book(x, [], "missing_in_2b"))
            continue
        j = add_2b(x)
        nb = rng.random() < g["NEVER_BOOKED"] * disc_scale
        draws["never_booked"][0] += nb; draws["never_booked"][1] += 1
        if nb:
            t2[j]["status"] = "missing_in_books"
            continue
        r = rng.random()
        if r < D["amount_mismatch"]:
            f = rng.choice([-1, 1]) * rng.uniform(0.02, 0.30)
            t = round(x["taxable"] * (1 + f), 2)
            if abs(t - x["taxable"]) <= g["TOLERANCE_RS"]:
                t = round(x["taxable"] + math.copysign(g["TOLERANCE_RS"] * 5, f), 2)
            ig, cg, sg = _tax_split(abs(t), x["rate"], x["sup"]["inter"]); sg_ = -1 if t < 0 else 1
            b = add_book(x, [j], "amount_mismatch", taxable=t, igst=sg_ * ig, cgst=sg_ * cg, sgst=sg_ * sg)
        elif r < D["amount_mismatch"] + D["tax_head_mismatch"]:
            tax = x["igst"] + x["cgst"] + x["sgst"]
            if x["igst"]:  # IGST booked as CGST + SGST
                half = round(tax / 2, 2); over = dict(igst=0.0, cgst=half, sgst=round(tax - half, 2))
            else:
                over = dict(igst=round(tax, 2), cgst=0.0, sgst=0.0)
            b = add_book(x, [j], "tax_head_mismatch", **over)
        else:
            b = add_book(x, [j], "ok")
        noisy(b)
        dd = tb[b]["status"] == "ok" and rng.random() < D["duplicate"]
        if tb[b]["status"] == "ok":
            draws["duplicate"][0] += dd; draws["duplicate"][1] += 1
        if dd:  # buyer books the same invoice twice
            dup = dict(books[b]); dup["inv_date"] = dup["inv_date"] + timedelta(days=rng.randint(0, 5))
            if rng.random() < 0.5:
                dup["inv_no"] = _reformat(x["no"], rng)
            books.append(dup); tb.append(dict(true=[], status="duplicate", tags="dup", group=""))

    # every 2B row of a supplier who never filed: none (non-filers omitted above); 2B rows with no books row stay
    # 'missing_in_books' only when flagged above; consolidated 2B rows are linked through their group.
    for j, t in enumerate(t2):
        if not t["books"] and t["status"] == "ok":
            t["status"] = "missing_in_books"

    # order by date (stable, deterministic) and assign row ids
    ob = sorted(range(len(books)), key=lambda i: (books[i]["inv_date"], books[i]["gstin"], books[i]["inv_no"], i))
    o2 = sorted(range(len(b2b)), key=lambda j: (b2b[j]["inv_date"], b2b[j]["gstin"], b2b[j]["inv_no"], j))
    bid = {i: f"B{n + 1:05d}" for n, i in enumerate(ob)}; jid = {j: f"G{n + 1:05d}" for n, j in enumerate(o2)}
    B = pd.DataFrame([dict(books[i], row_id=bid[i]) for i in ob])[COLS]
    G = pd.DataFrame([dict(b2b[j], row_id=jid[j]) for j in o2])[COLS]
    TB = pd.DataFrame([dict(row_id=bid[i], true_2b_id=";".join(jid[j] for j in tb[i]["true"]), true_status=tb[i]["status"],
                            is_exception=int(tb[i]["status"] != "ok"), grouped=int(bool(tb[i]["group"])),
                            group_id=tb[i]["group"], injected=tb[i]["tags"]) for i in ob])
    T2 = pd.DataFrame([dict(row_id=jid[j], true_status=t2[j]["status"],
                            linked_books=";".join(bid[i] for i in sorted(t2[j]["books"], key=lambda i: bid[i])))
                       for j in o2])
    for df in (B, G):
        df["inv_date"] = pd.to_datetime(df["inv_date"]).dt.strftime("%Y-%m-%d")
    meta = dict(seed=seed, generator=C.GENERATOR_VERSION, n_suppliers=len(sups), n_invoices=len(inv),
                non_filers=sum(s["non_filer"] for s in sups), buyer_state=buyer_state, cfg=cfg or {},
                supplier_gstins=[s["gstin"] for s in sups], disc_scale=disc_scale, hard=hard, draws=draws)
    return dict(books=B, gstr2b=G, truth_books=TB, truth_2b=T2, meta=meta)


# ---------------------------------------------------------------- self-test (mandatory, Part 2.2)
def _within(k, n, p, z=5.0):
    """Observed count k of n consistent with rate p (normal approximation, z sigma, +1 for small n). z = 5, not 4: the
    Part 10 sweeps run about 1,400 rate checks, and at 4 sigma one false alarm is expected now and then (it happened:
    seed 8, recurring 0.5, rounding 4.19 sigma, while the rate summed over 28 runs was 1.55 sigma LOW; NOTES)."""
    return abs(k - n * p) <= z * math.sqrt(max(n * p * (1 - p), 1e-9)) + 1


def self_test(d: dict, cfg: dict | None = None) -> dict:
    """(a) injected rates match configured rates within sampling error, (b) every true_2b_id exists, (c) no true link
    used twice except flagged groups, (d) supplier GSTINs pass the checksum before corruption. Raises on failure."""
    g = {k: getattr(C, k) for k in dir(C) if k.isupper()}; g.update(cfg or {})
    s = float((cfg or {}).get("DISC_SCALE", 1.0))
    TB, T2 = d["truth_books"], d["truth_2b"]
    out = {}
    # (d)
    bad = [x for x in d["meta"]["supplier_gstins"] if not is_valid(x)]
    assert not bad, f"(d) invalid supplier GSTINs before corruption: {bad[:3]}"
    out["d_gstins_valid"] = len(d["meta"]["supplier_gstins"])
    # (b)
    ids2b = set(d["gstr2b"]["row_id"])
    links = [j for v in TB["true_2b_id"] for j in v.split(";") if j]
    missing = [j for j in links if j not in ids2b]
    assert not missing, f"(b) true_2b_id not in GSTR-2B: {missing[:3]}"
    out["b_links"] = len(links)
    # (c)
    from collections import Counter
    cnt = Counter(links); grouped = set(TB.loc[TB.grouped == 1, "true_2b_id"].str.split(";").explode())
    reused = [j for j, c in cnt.items() if c > 1 and j not in grouped]
    assert not reused, f"(c) 2B rows linked twice outside flagged groups: {reused[:3]}"
    out["c_shared_links_all_grouped"] = sum(1 for c in cnt.values() if c > 1)
    # (a) rates among ungrouped linked books rows (the rows the discrepancy draw applied to)
    lin = TB[(TB.grouped == 0) & (TB.true_status.isin(["ok", "amount_mismatch", "tax_head_mismatch"]))]
    n = len(lin)
    a = {}
    for st, p in (("amount_mismatch", g["DISCREPANCY"]["amount_mismatch"] * s),
                  ("tax_head_mismatch", g["DISCREPANCY"]["tax_head_mismatch"] * s)):
        k = int((lin.true_status == st).sum()); a[st] = (k, n, p); assert _within(k, n, p), f"(a) {st}: {k}/{n} vs {p}"
    for tag, p in g["NOISE"].items():
        ok = TB[(TB.true_status == "ok") & (TB.grouped == 0)]
        k = int(ok.injected.str.split(",").apply(lambda t: tag in t).sum()); a[f"noise_{tag}"] = (k, len(ok), p)
        assert _within(k, len(ok), p), f"(a) noise {tag}: {k}/{len(ok)} vs {p}"
    for k, p in (("missing_random", g["DISCREPANCY"]["missing_random"] * s), ("never_booked", g["NEVER_BOOKED"] * s),
                 ("duplicate", g["DISCREPANCY"]["duplicate"] * s)):
        h, n_ = d["meta"]["draws"][k]; a[k] = (h, n_, p); assert _within(h, n_, p), f"(a) {k}: {h}/{n_} vs {p}"
    out["a_rates"] = {k: dict(observed=round(v[0] / max(v[1], 1), 4), configured=round(v[2], 4), n=v[1]) for k, v in a.items()}
    out["status_counts"] = TB.true_status.value_counts().to_dict()
    out["status_2b"] = T2.true_status.value_counts().to_dict()
    out["grouped_rows"] = int(TB.grouped.sum())
    return out


def write(d: dict, out: Path) -> dict:
    """Write the four CSVs (fixed formatting) and return their SHA-256 hashes."""
    out.mkdir(parents=True, exist_ok=True); h = {}
    for name in ("books", "gstr2b", "truth_books", "truth_2b"):
        p = out / f"{name}.csv"
        d[name].to_csv(p, index=False, float_format="%.2f", lineterminator="\n")
        h[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="data/gst_recon")
    a = ap.parse_args()
    d = generate(a.seed)
    print(self_test(d))
    print(write(d, Path(a.out) / f"seed_{a.seed}"))


if __name__ == "__main__":
    main()
