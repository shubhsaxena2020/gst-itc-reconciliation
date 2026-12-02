"""Plain-language explanation of each decision, in English or Hindi, for the report and the web demo.

For every purchase-register entry, `explain_row` returns language-neutral items (code, values): first the decision
(cleared, held for review and why, or not in GSTR-2B), then the evidence the matcher scores, compared between the entry
and its proposed (or closest) GSTR-2B line: which fields agree, how the others differ, and whether the supplier has
other GSTR-2B lines with the same amount (the usual cause of a mix-up). `render` turns the items into a sentence in
the chosen language. This describes the model's inputs for that pair; it is not a causal attribution of the score.
The decision itself (certified confidence threshold) is unchanged.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .normalize import gstin_variants, norm_invno

LANGS = ("en", "hi")
FIELDS = {"gstin": ("supplier GSTIN", "आपूर्तिकर्ता GSTIN"), "inv": ("invoice number", "इनवॉइस नंबर"),
          "amount": ("taxable value", "कर-योग्य मूल्य"), "rate": ("tax rate", "कर दर"),
          "date": ("invoice date", "इनवॉइस तारीख"), "doc": ("document type", "दस्तावेज़ का प्रकार")}
DOCS = {"INV": ("invoice", "इनवॉइस"), "CRN": ("credit note", "क्रेडिट नोट"), "DBN": ("debit note", "डेबिट नोट")}
PHRASES = {  # code -> (English, Hindi); {placeholders} come from the item's values
    "cleared": ("Cleared: confidence {conf} is at or above the certified cut-off {level}.",
                "स्वीकृत: भरोसा {conf} है, जो प्रमाणित सीमा {level} के बराबर या उससे ऊपर है।"),
    "held_low": ("Held for review: GSTR-2B line {inv} was found, but confidence {conf} is below the certified cut-off {level}.",
                 "समीक्षा के लिए रोका गया: GSTR-2B की पंक्ति {inv} मिली, पर भरोसा {conf} प्रमाणित सीमा {level} से कम है।"),
    "held_no_gstin": ("Held for review: the supplier GSTIN is missing in the register, so this entry is never cleared "
                      "automatically.",
                      "समीक्षा के लिए रोका गया: रजिस्टर में आपूर्तिकर्ता का GSTIN नहीं है, इसलिए यह प्रविष्टि कभी "
                      "अपने-आप स्वीकृत नहीं होती।"),
    "held_bad_amount": ("Held for review: an amount in this register entry could not be read, so it is never cleared "
                        "automatically; correct the amount and run again.",
                        "समीक्षा के लिए रोका गया: इस रजिस्टर प्रविष्टि की कोई राशि पढ़ी नहीं जा सकी, इसलिए यह कभी अपने-आप "
                        "स्वीकृत नहीं होती; राशि ठीक करके फिर से चलाएँ।"),
    "closest_only": ("Held for review: no reliable GSTR-2B match; the closest line is {inv}.",
                     "समीक्षा के लिए रोका गया: GSTR-2B में कोई भरोसेमंद मिलान नहीं; सबसे नज़दीकी पंक्ति {inv} है।"),
    "not_in_2b": ("Not in GSTR-2B: no line from this supplier or with this invoice number. The supplier may not have "
                  "filed it yet; the credit cannot be claimed until it appears.",
                  "GSTR-2B में नहीं: इस आपूर्तिकर्ता की या इस इनवॉइस नंबर की कोई पंक्ति नहीं है। हो सकता है "
                  "आपूर्तिकर्ता ने अभी फ़ाइल न किया हो; इसके दिखने तक क्रेडिट नहीं लिया जा सकता।"),
    "agree": ("Agrees: {fields}.", "मेल खाता है: {fields}।"),
    "gstin_typo": ("supplier GSTIN has a typo, corrected by its check digit ({a} vs {b})",
                   "आपूर्तिकर्ता GSTIN में टाइपिंग की गलती, जो चेक अंक से सुधारी गई ({a} बनाम {b})"),
    "gstin_differs": ("supplier GSTIN differs ({a} vs {b})", "आपूर्तिकर्ता GSTIN अलग है ({a} बनाम {b})"),
    "inv_format": ("same invoice number written differently ({a} vs {b})",
                   "वही इनवॉइस नंबर, अलग ढंग से लिखा गया ({a} बनाम {b})"),
    "inv_swap": ("invoice number has two characters swapped ({a} vs {b})",
                 "इनवॉइस नंबर में दो अक्षर आपस में बदले हुए हैं ({a} बनाम {b})"),
    "inv_lookalike": ("invoice number differs only in look-alike characters such as O/0 or S/5 ({a} vs {b})",
                      "इनवॉइस नंबर में केवल मिलते-जुलते अक्षरों का अंतर है, जैसे O/0 या S/5 ({a} बनाम {b})"),
    "inv_onechar": ("invoice number differs in one character ({a} vs {b})",
                    "इनवॉइस नंबर में एक अक्षर का अंतर है ({a} बनाम {b})"),
    "inv_differs": ("invoice number differs ({a} vs {b})", "इनवॉइस नंबर अलग है ({a} बनाम {b})"),
    "amt_round": ("taxable value differs by ₹{d} (rounding)", "कर-योग्य मूल्य में ₹{d} का अंतर (राउंडिंग)"),
    "amt_differs": ("taxable value differs by ₹{d} ({pct})", "कर-योग्य मूल्य में ₹{d} का अंतर ({pct})"),
    "tax_differs": ("tax amount differs by ₹{d}", "कर राशि में ₹{d} का अंतर"),
    "rate_differs": ("tax rate {a}% vs {b}%", "कर दर {a}% बनाम {b}%"),
    "date_apart": ("dates {n} day(s) apart", "तारीखों में {n} दिन का अंतर"),
    "date_swap": ("day and month swapped ({a} vs {b})", "दिन और महीना आपस में बदले हुए ({a} बनाम {b})"),
    "date_missing": ("invoice date missing in the register", "रजिस्टर में इनवॉइस तारीख नहीं है"),
    "doc_differs": ("document type differs ({a} vs {b})", "दस्तावेज़ का प्रकार अलग है ({a} बनाम {b})"),
    "siblings": ("the supplier has {n} other GSTR-2B line(s) with the same amount ({ex}), so a mix-up is possible",
                 "इस आपूर्तिकर्ता की GSTR-2B में इसी राशि की {n} और पंक्ति(याँ) हैं ({ex}), इसलिए गड़बड़ी संभव है"),
    "differs": ("Differences: {items}.", "अंतर: {items}।"),
}
DECISIONS = ("cleared", "held_low", "held_no_gstin", "held_bad_amount", "closest_only", "not_in_2b")


def inr(x: float) -> str:
    """Rupees with Indian digit grouping: 1234567.5 -> '12,34,567.50'."""
    neg, x = x < 0, abs(float(x))
    whole, frac = f"{x:.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = ",".join(re.findall(r"\d{1,2}", head[::-1]))[::-1]
        whole = f"{head},{tail}"
    return ("-" if neg else "") + f"{whole}.{frac}"


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "None", "nan", "NaN")


def _inv(a: str, b: str) -> tuple[str, dict] | None:
    """How two invoice numbers differ (same classes as the Excel report's reason codes); None if identical."""
    a, b = str(a), str(b)
    if a.strip() == b.strip():
        return None
    na, nb = norm_invno(a), norm_invno(b)

    def compact(s):
        return re.sub(r"\d+", lambda m: m.group(0).lstrip("0") or "0", re.sub(r"[^0-9A-Z]", "", s.upper()))
    v = dict(a=a, b=b)
    if na == nb or compact(a) == compact(b):
        return "inv_format", v
    if len(na) == len(nb):
        d = [k for k in range(len(na)) if na[k] != nb[k]]
        if len(d) == 2 and d[1] == d[0] + 1 and na[d[0]] == nb[d[1]] and na[d[1]] == nb[d[0]]:
            return "inv_swap", v
        look = str.maketrans("OILSBZ", "011582")
        if na.translate(look) == nb.translate(look):
            return "inv_lookalike", v
        if len(d) == 1:
            return "inv_onechar", v
    return "inv_differs", v


def explain_row(r, b, status: str, conf: float | None = None, level: float | None = None,
                siblings: list | None = None) -> list[tuple[str, dict]]:
    """r: the register entry; b: its proposed or closest GSTR-2B line (None if there is none); status: one of
    DECISIONS. Rows are anything with the tool's column attributes (namedtuples or Series)."""
    assert status in DECISIONS, status
    pct = lambda x: f"{x * 100:.3f}%"  # noqa: E731
    head = dict(conf=pct(conf) if conf is not None else "", level=pct(level) if level is not None and np.isfinite(level) else "",
                inv=str(b.inv_no) if b is not None else "")
    items: list[tuple[str, dict]] = [(status, head)]
    if b is None:
        return items
    agree, diff = [], []
    g1, g2 = str(r.supplier_gstin), str(b.supplier_gstin)
    if _blank(r.supplier_gstin):
        pass  # already the decision
    elif g1 == g2:
        agree.append("gstin")
    else:
        diff.append(("gstin_typo" if g2 in gstin_variants(g1) else "gstin_differs", dict(a=g1, b=g2)))
    iv = _inv(r.inv_no, b.inv_no)
    if iv is None:
        agree.append("inv")
    else:
        diff.append(iv)
    dv = float(r.taxable) - float(b.taxable)
    if abs(dv) < 0.01:
        agree.append("amount")
        dt = float(r.itc) - float(b.itc)
        if abs(dt) >= 0.01:
            diff.append(("tax_differs", dict(d=inr(abs(dt)))))
    elif abs(dv) <= 1:
        diff.append(("amt_round", dict(d=inr(abs(dv)))))
    else:
        diff.append(("amt_differs", dict(d=inr(abs(dv)), pct=f"{abs(dv) / max(abs(float(b.taxable)), 1.0):.1%}")))
    if int(r.rate) == int(b.rate):
        agree.append("rate")
    else:
        diff.append(("rate_differs", dict(a=int(r.rate), b=int(b.rate))))
    d1, d2 = pd.Timestamp(r.inv_date), pd.Timestamp(b.inv_date)
    if pd.isna(d1):
        diff.append(("date_missing", {}))
    elif pd.notna(d2) and d1 == d2:
        agree.append("date")
    elif pd.notna(d2):
        if d1.day <= 12 and d1.day == d2.month and d1.month == d2.day and d1 != d2:
            diff.append(("date_swap", dict(a=f"{d1:%d-%m-%Y}", b=f"{d2:%d-%m-%Y}")))
        else:
            diff.append(("date_apart", dict(n=abs((d1 - d2).days))))
    if str(r.doc_type) == str(b.doc_type):
        agree.append("doc")
    else:
        diff.append(("doc_differs", dict(a=str(r.doc_type), b=str(b.doc_type))))
    if siblings:
        diff.append(("siblings", dict(n=len(siblings), ex=", ".join(map(str, siblings[:3])) + (" ..." if len(siblings) > 3 else ""))))
    if agree:
        items.append(("agree", dict(fields=agree)))
    if diff:
        items.append(("differs", dict(items=diff)))
    return items


def render(items: list[tuple[str, dict]], lang: str = "en") -> str:
    k = LANGS.index(lang)
    out = []
    for code, v in items:
        if code == "agree":
            out.append(PHRASES[code][k].format(fields=", ".join(FIELDS[f][k] for f in v["fields"])))
        elif code == "differs":
            out.append(PHRASES[code][k].format(items="; ".join(_one(c, w, k) for c, w in v["items"])))
        else:
            out.append(_one(code, v, k))
    return " ".join(out)


def _one(code: str, v: dict, k: int) -> str:
    if code == "doc_differs":
        v = dict(a=DOCS.get(v["a"], (v["a"],) * 2)[k], b=DOCS.get(v["b"], (v["b"],) * 2)[k])
    return PHRASES[code][k].format(**v)


def explain_all(pr: pd.DataFrame, b2b: pd.DataFrame, a: np.ndarray, p: np.ndarray, clear: np.ndarray, closest: dict,
                level: float, no_gstin: np.ndarray, bad_amount: np.ndarray | None = None) -> list[list[tuple[str, dict]]]:
    """Items for every register row (positions 0..n-1 of pr), in the tool's terms."""
    from .xlsx_report import sibling_index
    sib = sibling_index(b2b)
    pr_rows, b_rows = list(pr.itertuples(index=False)), list(b2b.itertuples(index=False))
    out = []
    for i, r in enumerate(pr_rows):
        j = int(a[i]); k = j if j >= 0 else int(closest.get(i, -1))
        b = b_rows[k] if k >= 0 else None
        if no_gstin[i]:
            status = "held_no_gstin"
        elif bad_amount is not None and bad_amount[i]:
            status = "held_bad_amount"
        elif clear[i]:
            status = "cleared"
        elif j >= 0:
            status = "held_low"
        elif k >= 0:
            status = "closest_only"
        else:
            status = "not_in_2b"
        sibs = None
        if b is not None:
            key = (str(b.supplier_gstin), float(round(float(b.taxable), 0)))
            sibs = [inv for row, inv in sib.get(key, []) if row != b2b.index[k]]
        out.append(explain_row(r, b, status, conf=float(p[i]) if j >= 0 else None,
                               level=level if status in ("cleared", "held_low") else None, siblings=sibs))
    return out


def status_of(items: list[tuple[str, dict]]) -> str:
    return items[0][0]


def supplier_summary(rep: pd.DataFrame) -> pd.DataFrame:
    """Per supplier GSTIN: entries cleared / held / not in GSTR-2B and the input tax credit (ITC) involved. `rep` needs
    supplier_gstin, itc and status (one of DECISIONS). 'ITC at stake' = ITC of every entry that was not cleared."""
    d = rep.assign(itc=pd.to_numeric(rep["itc"]).abs(),
                   supplier_gstin=rep["supplier_gstin"].map(lambda g: "(missing)" if _blank(g) else str(g)))
    d["cleared"] = d.status == "cleared"
    d["not_in_2b"] = d.status == "not_in_2b"
    d["held"] = ~d.cleared & ~d.not_in_2b
    d["itc_cleared"] = d.itc.where(d.cleared, 0.0)
    g = d.groupby("supplier_gstin")
    out = pd.DataFrame({"entries": g.size(), "cleared": g.cleared.sum(), "held": g.held.sum(),
                        "not_in_2b": g.not_in_2b.sum(), "itc_total": g.itc.sum(), "itc_cleared": g.itc_cleared.sum()})
    out["itc_at_stake"] = out.itc_total - out.itc_cleared
    out = out.reset_index().sort_values(["itc_at_stake", "itc_total"], ascending=False).reset_index(drop=True)
    for c in ("entries", "cleared", "held", "not_in_2b"):
        out[c] = out[c].astype(int)
    return out
