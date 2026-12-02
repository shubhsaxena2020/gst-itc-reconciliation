"""Local web demo of the reconcile tool: upload a GSTR-2B and a purchase register, pick a certified target, see the result.

    python -m gstrecon.web            # opens http://127.0.0.1:5000 in the browser
    python -m gstrecon.web --port 8080 --no-browser

Runs only on this computer (bound to 127.0.0.1). Uploaded files go to a temporary folder that is deleted as soon as the
run ends; the Excel and CSV reports and the result page are kept in memory (the last few runs) until the demo is
closed. Nothing is sent anywhere. Needs Flask (pip install flask) and openpyxl for Excel files.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import secrets
import shutil
import tempfile
import zipfile
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from flask import Flask, abort, redirect, render_template_string, request, send_file, url_for
from werkzeug.utils import secure_filename

from . import reconcile as rc
from . import why
from .anonymise import META_FILE

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {".csv", ".xlsx", ".xlsm", ".xls", ".json"}
KEEP_REPORTS = 5
TOP_ROWS = 25        # held / cleared rows shown on the page (all of them are in the downloads)
TOP_SUPPLIERS = 20
DEMOS = {  # key: (label, purchase register, GSTR-2B), relative to the repository
    "demo": ("Demo month: 524 register entries (CSV)", "demo/purchase_register.csv", "demo/gstr2b_B2B.csv"),
    "tally_json": ("Tally-style register (CSV) + portal GSTR-2B JSON", "tests/fixtures/purchase_register_tally.csv",
                   "tests/fixtures/gstr2b_portal_v4_totals.json"),
    "busy_excel": ("Busy-style register (Excel) + portal GSTR-2B Excel", "tests/fixtures/purchase_register_busy.xlsx",
                   "tests/fixtures/gstr2b_portal.xlsx"),
}
CERT_ON = re.compile(r"certified for false-clearance rate <= \S+ on (.+?); re-certify")  # from the tool's own output line

# Every user-facing string, by language. Placeholders are filled at render time.
T = {"en": dict(
    lang_name="English", other="हिन्दी",
    title="GST input tax credit reconciliation",
    sub="Matches a purchase register against GSTR-2B and clears only what it can clear within a certified error "
        "target; everything else is held for a person, with a plain reason.",
    privacy_b="Runs only on this computer.",
    privacy="No data leaves the machine. Uploaded files are written to a temporary folder and deleted as soon as the run "
            "ends; the reports are held in memory until you close the demo.",
    could_not="Could not run:", technical="Technical detail (for support)",
    b2b_label="GSTR-2B (portal JSON or Excel, or a CSV)",
    pr_label="Purchase register (CSV or Excel; Tally and Busy headings are recognised)",
    meta_label="Optional: anon_meta.json, if the files came from the anonymiser",
    target_label="Target: share of cleared entries that may be wrong",
    run="Reconcile", working="Working… (a few seconds)",
    demo_b="Try the demo data", demo_small="(synthetic: every GSTIN, invoice and amount is generated)",
    demo_set="Data set", target="Target", demo_button="Try the demo data",
    result="Result", cleared="cleared", review="for review: a GSTR-2B line is close, but not certain enough",
    unmatched="unmatched: no GSTR-2B entry from this supplier or invoice",
    itc_cleared="ITC cleared, of ₹{total}", itc_stake="ITC at stake: held for review or not in GSTR-2B",
    entries="{n} register entries.",
    promise_h="What “cleared” promises",
    promise="At most 1 in {one_in} cleared entries is expected to be wrong (target {alpha}). The cut-off was certified "
            "so that this holds with at least 90% probability, on {certified_on}. The promise is about data like that: "
            "before you rely on it for your own books, have a person check a sample of entries and re-certify (the "
            "Excel report explains how).",
    dl_excel="Download the Excel report", dl_csv="Download the CSV (with the reason for every entry)",
    masked="Masked mode:",
    caveat_b="Legal caveat.",
    caveat="A match with GSTR-2B is necessary, not sufficient, for input tax credit: s.16(2) conditions (receipt of the "
           "goods or services, tax actually paid, payment to the supplier within 180 days) and the blocked credits of "
           "s.17(5) still apply to every cleared entry.",
    sup_h="Suppliers with the most credit at stake", sup_note="Top {k} of {n} suppliers; all of them are on the BY "
          "SUPPLIER sheet of the Excel report.",
    col_gstin="Supplier GSTIN", col_entries="Entries", col_cleared="Cleared", col_held="Held", col_not2b="Not in GSTR-2B",
    col_stake="ITC at stake (₹)", col_inv="Invoice", col_date="Date", col_itc="ITC (₹)", col_match="GSTR-2B line",
    col_why="Why",
    held_h="Held for review: the {k} with the most credit (largest ITC first)", nothing_held="Nothing was held.",
    cleared_h="Cleared: the {k} largest, and why each was cleared",
    full_list="Every entry, with its reason, is in the CSV and Excel downloads.",
    err_both="choose both files: the GSTR-2B and the purchase register.",
    err_type="{name}: unsupported file type. Use CSV, Excel (.xlsx) or the JSON file downloaded from the GST portal.",
    err_empty="{name} is empty: the file has no content. Choose it again, or export it again from your accounting software.",
    err_same="You chose the same file twice. Choose the GSTR-2B in the first box and the purchase register in the second.",
    err_swapped="{name} looks like a GSTR-2B downloaded from the GST portal, but it was chosen as the purchase register. "
                "Swap the two files.",
    err_missing="{file} is missing columns we need: {cols}. Columns we found: {found}. Check that the first row of the "
                "sheet holds the column headings (Tally and Busy exports are recognised as they are).",
    err_header="We could not find the column headings in {file}. The sheet needs one row of headings, such as GSTIN, "
               "Invoice No., Invoice Date and Taxable Value, above the entries.",
    err_no2b="{file} does not look like a GSTR-2B: it has no B2B table. Download GSTR-2B from the GST portal (Returns, "
             "then GSTR-2B) as JSON or Excel and choose that file.",
    err_alpha="This target is not certified for this model. Choose one of the targets in the list.",
    err_excel="{file} could not be opened as an Excel workbook. If it has a password, remove it; otherwise open it in "
              "Excel and save it again as .xlsx, or as CSV.",
    err_text="{file} could not be read as text. In Excel, use Save As and choose “CSV UTF-8”.",
    err_no_entries="{file} has column headings but no invoice entries.",
    err_generic="the files could not be read as a GSTR-2B and a purchase register. Check that you chose the right files.",
    err_large="the files are too large for this demo (limit {mb} MB per request); run the command-line tool instead.",
    the_pr="the purchase register ({name})", the_b2b="the GSTR-2B file ({name})",
    fields=dict(supplier_gstin="supplier GSTIN", inv_no="invoice number", inv_date="invoice date", taxable="taxable value"),
    warn_h="Please check:",
    warn_no_common="None of the suppliers in the purchase register appear in this GSTR-2B. Check that both files are for "
                   "the same business (GSTIN) and the same month.",
    warn_period="Most invoices in the purchase register are from {m1}, but most in the GSTR-2B are from {m2}. Check "
                "that you chose the matching month.",
    warn_amount="{n} register entries have an amount that could not be read (for example “500 Dr”); they were held for "
                "review, not read as zero. Correct them in the register and run again.",
    demos=dict(demo="Demo month: 524 register entries (CSV)", tally_json="Tally-style register (CSV) + portal GSTR-2B JSON",
               busy_excel="Busy-style register (Excel) + portal GSTR-2B Excel"),
), "hi": dict(
    lang_name="हिन्दी", other="English",
    title="GST इनपुट टैक्स क्रेडिट मिलान",
    sub="खरीद रजिस्टर का GSTR-2B से मिलान करता है और केवल वही प्रविष्टियाँ स्वीकृत करता है जो प्रमाणित त्रुटि-सीमा के "
        "भीतर स्वीकृत की जा सकती हैं; बाकी सब किसी व्यक्ति की समीक्षा के लिए रोकी जाती हैं, साथ में सीधा कारण।",
    privacy_b="केवल इसी कंप्यूटर पर चलता है।",
    privacy="कोई डेटा इस मशीन से बाहर नहीं जाता। अपलोड की गई फ़ाइलें एक अस्थायी फ़ोल्डर में रखी जाती हैं और जाँच पूरी होते "
            "ही मिटा दी जाती हैं; रिपोर्ट डेमो बंद करने तक मेमोरी में रहती हैं।",
    could_not="नहीं चल सका:", technical="तकनीकी विवरण (सहायता के लिए)",
    b2b_label="GSTR-2B (पोर्टल की JSON या Excel फ़ाइल, या CSV)",
    pr_label="खरीद रजिस्टर (CSV या Excel; Tally और Busy के कॉलम-शीर्षक पहचाने जाते हैं)",
    meta_label="वैकल्पिक: anon_meta.json, यदि फ़ाइलें anonymiser से बनी हैं",
    target_label="लक्ष्य: स्वीकृत प्रविष्टियों में से कितनी गलत हो सकती हैं",
    run="मिलान करें", working="काम चल रहा है… (कुछ सेकंड)",
    demo_b="डेमो डेटा आज़माएँ", demo_small="(कृत्रिम: हर GSTIN, इनवॉइस और राशि बनाई गई है)",
    demo_set="डेटा सेट", target="लक्ष्य", demo_button="डेमो डेटा आज़माएँ",
    result="परिणाम", cleared="स्वीकृत", review="समीक्षा के लिए: GSTR-2B की एक पंक्ति करीब है, पर पर्याप्त निश्चित नहीं",
    unmatched="बेमेल: इस आपूर्तिकर्ता या इनवॉइस की कोई GSTR-2B प्रविष्टि नहीं",
    itc_cleared="ITC स्वीकृत, कुल ₹{total} में से", itc_stake="दाँव पर ITC: समीक्षा के लिए रोका गया या GSTR-2B में नहीं",
    entries="रजिस्टर में {n} प्रविष्टियाँ।",
    promise_h="“स्वीकृत” का वादा क्या है",
    promise="स्वीकृत प्रविष्टियों में से {one_in} में अधिकतम 1 के गलत होने की आशंका है (लक्ष्य {alpha})। सीमा इस तरह "
            "प्रमाणित की गई है कि यह कम से कम 90% संभावना के साथ सही रहे; प्रमाणन का आधार: {certified_on}। यह वादा उसी "
            "तरह के डेटा के लिए है: अपने खातों के लिए इस पर भरोसा करने से पहले किसी व्यक्ति से कुछ प्रविष्टियों के नमूने की "
            "जाँच करवाएँ और दोबारा प्रमाणित करें (Excel रिपोर्ट में तरीका बताया गया है)।",
    dl_excel="Excel रिपोर्ट डाउनलोड करें (अंग्रेज़ी में)", dl_csv="CSV डाउनलोड करें (हर प्रविष्टि के कारण के साथ)",
    masked="मास्क मोड:",
    caveat_b="कानूनी सावधानी।",
    caveat="इनपुट टैक्स क्रेडिट के लिए GSTR-2B से मिलान ज़रूरी है, पर पर्याप्त नहीं: धारा 16(2) की शर्तें (माल या सेवा की "
           "प्राप्ति, कर का वास्तव में भुगतान, आपूर्तिकर्ता को 180 दिनों के भीतर भुगतान) और धारा 17(5) के अवरुद्ध क्रेडिट हर "
           "स्वीकृत प्रविष्टि पर लागू रहते हैं।",
    sup_h="सबसे ज़्यादा क्रेडिट दाँव पर वाले आपूर्तिकर्ता",
    sup_note="{n} में से शीर्ष {k} आपूर्तिकर्ता; सभी Excel रिपोर्ट की BY SUPPLIER शीट में हैं।",
    col_gstin="आपूर्तिकर्ता GSTIN", col_entries="प्रविष्टियाँ", col_cleared="स्वीकृत", col_held="रोकी गईं",
    col_not2b="GSTR-2B में नहीं", col_stake="दाँव पर ITC (₹)", col_inv="इनवॉइस", col_date="तारीख", col_itc="ITC (₹)",
    col_match="GSTR-2B पंक्ति", col_why="कारण",
    held_h="समीक्षा के लिए रोकी गईं: सबसे ज़्यादा क्रेडिट वाली {k} (सबसे बड़ा ITC पहले)", nothing_held="कुछ भी नहीं रोका गया।",
    cleared_h="स्वीकृत: सबसे बड़ी {k}, और हर एक के स्वीकृत होने का कारण",
    full_list="हर प्रविष्टि, उसके कारण के साथ, CSV और Excel डाउनलोड में है।",
    err_both="दोनों फ़ाइलें चुनें: GSTR-2B और खरीद रजिस्टर।",
    err_type="{name}: यह फ़ाइल प्रकार नहीं चलता। CSV, Excel (.xlsx) या GST पोर्टल से डाउनलोड की गई JSON फ़ाइल चुनें।",
    err_empty="{name} खाली है: फ़ाइल में कुछ नहीं है। इसे फिर से चुनें, या अपने अकाउंटिंग सॉफ़्टवेयर से दोबारा एक्सपोर्ट करें।",
    err_same="आपने एक ही फ़ाइल दो बार चुनी है। पहले खाने में GSTR-2B और दूसरे में खरीद रजिस्टर चुनें।",
    err_swapped="{name} GST पोर्टल से डाउनलोड की गई GSTR-2B जैसी दिखती है, पर इसे खरीद रजिस्टर के रूप में चुना गया है। "
                "दोनों फ़ाइलें आपस में बदल दें।",
    err_missing="{file} में ज़रूरी कॉलम नहीं मिले: {cols}। जो कॉलम मिले: {found}। देखें कि शीट की पहली पंक्ति में कॉलम-शीर्षक "
                "हों (Tally और Busy के एक्सपोर्ट जैसे हैं वैसे ही पहचाने जाते हैं)।",
    err_header="{file} में कॉलम-शीर्षक नहीं मिले। प्रविष्टियों के ऊपर शीर्षकों की एक पंक्ति होनी चाहिए, जैसे GSTIN, "
               "Invoice No., Invoice Date और Taxable Value।",
    err_no2b="{file} GSTR-2B जैसी नहीं दिखती: इसमें B2B तालिका नहीं है। GST पोर्टल से GSTR-2B (Returns, फिर GSTR-2B) JSON "
             "या Excel में डाउनलोड करें और वही फ़ाइल चुनें।",
    err_alpha="यह लक्ष्य इस मॉडल के लिए प्रमाणित नहीं है। सूची में से कोई लक्ष्य चुनें।",
    err_excel="{file} को Excel वर्कबुक के रूप में नहीं खोला जा सका। अगर इस पर पासवर्ड है तो हटा दें; नहीं तो इसे Excel में "
              "खोलकर .xlsx या CSV के रूप में दोबारा सेव करें।",
    err_text="{file} को टेक्स्ट के रूप में नहीं पढ़ा जा सका। Excel में Save As चुनें और “CSV UTF-8” चुनें।",
    err_no_entries="{file} में कॉलम-शीर्षक हैं, पर कोई इनवॉइस प्रविष्टि नहीं है।",
    err_generic="फ़ाइलें GSTR-2B और खरीद रजिस्टर के रूप में नहीं पढ़ी जा सकीं। देखें कि आपने सही फ़ाइलें चुनी हैं।",
    err_large="फ़ाइलें इस डेमो के लिए बहुत बड़ी हैं (सीमा {mb} MB प्रति अनुरोध); इसके बजाय कमांड-लाइन टूल चलाएँ।",
    the_pr="खरीद रजिस्टर ({name})", the_b2b="GSTR-2B फ़ाइल ({name})",
    fields=dict(supplier_gstin="आपूर्तिकर्ता GSTIN", inv_no="इनवॉइस नंबर", inv_date="इनवॉइस तारीख",
                taxable="कर-योग्य मूल्य"),
    warn_h="कृपया जाँचें:",
    warn_no_common="खरीद रजिस्टर का कोई भी आपूर्तिकर्ता इस GSTR-2B में नहीं है। देखें कि दोनों फ़ाइलें एक ही व्यवसाय (GSTIN) "
                   "और एक ही महीने की हों।",
    warn_period="खरीद रजिस्टर के ज़्यादातर इनवॉइस {m1} के हैं, पर GSTR-2B के ज़्यादातर {m2} के। देखें कि आपने सही महीना चुना है।",
    warn_amount="रजिस्टर की {n} प्रविष्टियों की राशि पढ़ी नहीं जा सकी (जैसे “500 Dr”); उन्हें शून्य नहीं माना गया, बल्कि "
                "समीक्षा के लिए रोका गया। रजिस्टर में इन्हें ठीक करके फिर से चलाएँ।",
    demos=dict(demo="डेमो महीना: रजिस्टर में 524 प्रविष्टियाँ (CSV)", tally_json="Tally-शैली रजिस्टर (CSV) + पोर्टल GSTR-2B JSON",
               busy_excel="Busy-शैली रजिस्टर (Excel) + पोर्टल GSTR-2B Excel"),
)}


def _looks_like_2b_excel(path: Path) -> bool:
    from .ingest import is_gstr2b_excel
    try:
        return is_gstr2b_excel(path)
    except Exception:  # not a readable workbook: the tool's own reader will say so
        return False


def _alphas(model: Path) -> tuple[list[float], float | None]:
    tp = rc.thresholds_path(model)
    if not tp.exists():
        return [], None
    th = sorted((float(k) for k in json.loads(tp.read_text())["thresholds"]), reverse=True)
    return th, (min(th) if th else None)


def _lang(form: bool = True) -> str:
    """Language from the form or query string, else the cookie. form=False never parses the request body (needed
    when the body itself is the problem, e.g. too large)."""
    lang = ((request.values if form else request.args).get("lang") or request.cookies.get("lang") or "en")
    return lang if lang in T else "en"


def _rows(rep: pd.DataFrame, k: int) -> list[dict]:
    top = rep.assign(_a=rep.itc.abs()).sort_values("_a", ascending=False).head(k)
    cols = ["supplier_gstin", "inv_no", "inv_date", "itc", "gstr2b_inv_no", "_items"]  # itertuples renames '_items'
    return [dict(supplier_gstin=g, inv_no=n, inv_date=d, itc=abs(float(v)), gstr2b_inv_no=m, items=x)
            for g, n, d, v, m, x in zip(*(top[c] for c in cols))]


def _csv(rep: pd.DataFrame, lang: str) -> bytes:
    out = rep.drop(columns=["_items"]).assign(why=[why.render(x, lang) for x in rep["_items"]])
    return out.to_csv(index=False).encode("utf-8-sig")  # BOM: Excel then shows Hindi and ₹ correctly


def _reconcile(pr: Path, b2b: Path, alpha: float, work: Path, files: str) -> tuple[dict, bytes, dict]:
    """Run the tool exactly as the command line does; return the (language-neutral) page data, the Excel report and the
    CSV report in each language."""
    out, xl, log = work / "report.csv", work / "report.xlsx", io.StringIO()
    with contextlib.redirect_stdout(log):
        r = rc.run(str(pr), str(b2b), str(out), alpha=alpha, xlsx=str(xl))
    rep = r["report"]
    status = rep["_items"].map(why.status_of)
    clear = (status == "cleared").to_numpy()
    no_line = rep["_items"].map(len).to_numpy() == 1  # no proposed or closest GSTR-2B line: the UNMATCHED PR sheet
    itc = pd.to_numeric(rep.itc).abs()
    sup = r["suppliers"]
    res = dict(files=files, n=len(rep), cleared=int(clear.sum()), review=int((~clear & ~no_line).sum()),
               unmatched=int((~clear & no_line).sum()), cleared_pct=f"{clear.mean():.1%}" if len(rep) else "0%",
               itc_cleared=float(itc[clear].sum()), itc_total=float(itc.sum()), itc_stake=float(itc[~clear].sum()),
               alpha=f"{alpha * 100:g}%", one_in=f"{round(1 / alpha):,}",
               certified_on=(CERT_ON.findall(log.getvalue()) or ["its calibration data"])[0],
               warnings=[ln.removeprefix("WARNING: ") for ln in log.getvalue().splitlines() if ln.startswith("WARNING")],
               held=_rows(rep[~clear], TOP_ROWS), cleared_rows=_rows(rep[clear], TOP_ROWS),
               suppliers=sup.head(TOP_SUPPLIERS).to_dict("records"), n_suppliers=len(sup))
    res["checks"] = checks(r["b2b"], rep.inv_date, rep.supplier_gstin, status)
    return res, xl.read_bytes(), {lang: _csv(rep, lang) for lang in T}


def friendly(msg: str, names: dict, lang: str) -> dict:
    """The tool's own (technical) error message -> what a non-technical user should do, in their language.
    names: {path string: ("pr" | "b2b", display name)}. The original message is kept as technical detail."""
    t = T[lang]
    file = t["the_pr"].format(name="?")
    for path, (role, name) in names.items():
        if path and path in msg:
            file = t["the_pr" if role == "pr" else "the_b2b"].format(name=name)
            break
    m = re.search(r"missing required columns \[(.*?)\]; found \[(.*?)\]", msg)
    if m:
        cols = [c.strip(" '\"") for c in m.group(1).split(",") if c.strip()]
        found = [c.strip(" '\"") for c in m.group(2).split(",") if c.strip()]
        text = t["err_missing"].format(file=file, cols=", ".join(t["fields"].get(c, c) for c in cols),
                                       found=(", ".join(found[:12]) + (" ..." if len(found) > 12 else "")) or "-")
    elif "could not find a header row" in msg:
        text = t["err_header"].format(file=file)
    elif "no GSTR-2B table" in msg:
        text = t["err_no2b"].format(file=file)
    elif "is not certified" in msg or "choose a target" in msg:
        text = t["err_alpha"]
    elif re.search(r"zip file|Excel file format|BadZip|encrypt|password|xlrd|workbook", msg, re.I):
        text = t["err_excel"].format(file=file)
    elif re.search(r"codec can't decode|UnicodeDecode", msg, re.I):
        text = t["err_text"].format(file=file)
    else:
        text = t["err_generic"]
    return dict(text=text, detail=msg)


def checks(b2b: pd.DataFrame, pr_dates: pd.Series, pr_gstins: pd.Series, statuses=()) -> list[tuple[str, dict]]:
    """Warnings (not errors) a user should see: no supplier in common, the two files are for different months, or
    amounts that could not be read."""
    out = []
    n_bad = sum(1 for x in statuses if x == "held_bad_amount")
    if n_bad:
        out.append(("warn_amount", dict(n=n_bad)))
    g_pr = {str(g) for g in pr_gstins if not why._blank(g)}
    if g_pr and not g_pr & {str(g) for g in b2b.supplier_gstin}:
        out.append(("warn_no_common", {}))
    d1 = pd.to_datetime(pr_dates, errors="coerce").dropna(); d2 = pd.to_datetime(b2b.inv_date, errors="coerce").dropna()
    if len(d1) and len(d2):
        m1, m2 = d1.median(), d2.median()
        if abs((m1 - m2).days) > 45:
            out.append(("warn_period", dict(m1=f"{m1:%m-%Y}", m2=f"{m2:%m-%Y}")))
    return out


PAGE = """<!doctype html>
<html lang="{{ lang }}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ t.title }}</title>
<style>
 :root { --bg:#f7f7f5; --fg:#1d1d1b; --muted:#5d5d58; --card:#fff; --line:#dcdcd6; --accent:#1f5f8b; --ok:#2e7d32;
         --warn:#a15c00; --bad:#b3261e; }
 * { box-sizing:border-box } body { margin:0; background:var(--bg); color:var(--fg);
   font:15px/1.5 system-ui, -apple-system, "Segoe UI", "Nirmala UI", "Noto Sans Devanagari", sans-serif }
 main { max-width:1100px; margin:0 auto; padding:20px 16px 40px } h1 { font-size:1.5rem; margin:0 0 4px }
 .top { display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap }
 .lang a { color:var(--accent); font-weight:600 } .lang span { color:var(--muted) }
 .sub { color:var(--muted); margin:0 0 16px } .card { background:var(--card); border:1px solid var(--line);
   border-radius:8px; padding:16px; margin:14px 0 } label { display:block; font-weight:600; margin:10px 0 4px }
 .row { display:flex; gap:16px; flex-wrap:wrap } .row > div { flex:1 1 260px }
 button { background:var(--accent); color:#fff; border:0; border-radius:6px; padding:9px 16px; font-size:15px;
   cursor:pointer; margin-top:12px } button.alt { background:#fff; color:var(--accent); border:1px solid var(--accent) }
 .privacy { border-left:4px solid var(--ok) } .warn { border-left:4px solid var(--warn); background:#fff8ec }
 .err { border-left:4px solid var(--bad); background:#fdf0ef } .promise { border-left:4px solid var(--accent) }
 .stats { display:flex; gap:12px; flex-wrap:wrap }
 .stat { flex:1 1 160px; border:1px solid var(--line); border-radius:8px; padding:10px 14px; background:var(--card) }
 .stat b { display:block; font-size:1.6rem } .stat span { color:var(--muted); font-size:.9rem }
 table { border-collapse:collapse; width:100%; font-size:.9rem } th, td { text-align:left; padding:6px 8px;
   border-bottom:1px solid var(--line); vertical-align:top } th { background:#efefea } td.num, th.num { text-align:right;
   white-space:nowrap } .scroll { overflow-x:auto } small { color:var(--muted) } td.why { min-width:320px }
 details summary { cursor:pointer; color:var(--muted) }
</style></head><body><main>
<div class="top"><h1>{{ t.title }}</h1>
 {% if other %}<div class="lang"><span>{{ t.lang_name }}</span> · <a href="{{ other_url }}" hreflang="{{ other }}">{{ t.other }}</a></div>{% endif %}</div>
<p class="sub">{{ t.sub }}</p>
<div class="card privacy"><b>{{ t.privacy_b }}</b> {{ t.privacy }}</div>
{% if error %}<div class="card err"><b>{{ t.could_not }}</b> {{ error.text }}
 {% if error.detail %}<details><summary>{{ t.technical }}</summary><small>{{ error.detail }}</small></details>{% endif %}
</div>{% endif %}
<form class="card" method="post" action="{{ url_for('run_upload') }}" enctype="multipart/form-data" onsubmit="busy(this)">
 <input type="hidden" name="lang" value="{{ lang }}">
 <div class="row">
  <div><label for="b2b">{{ t.b2b_label }}</label><input id="b2b" type="file" name="b2b" required></div>
  <div><label for="pr">{{ t.pr_label }}</label><input id="pr" type="file" name="pr" required></div>
 </div>
 <label for="meta">{{ t.meta_label }}</label>
 <input id="meta" type="file" name="meta">
 <label for="alpha">{{ t.target_label }}</label>
 <select id="alpha" name="alpha">{% for a in alphas %}<option value="{{ a }}" {% if a == default_alpha %}selected{% endif %}>
   {{ '%g' % (a * 100) }}%</option>{% endfor %}</select>
 <div><button type="submit">{{ t.run }}</button></div>
</form>
<form class="card" method="post" action="{{ url_for('run_demo') }}" onsubmit="busy(this)">
 <input type="hidden" name="lang" value="{{ lang }}">
 <b>{{ t.demo_b }}</b> <small>{{ t.demo_small }}</small>
 <div class="row"><div><label for="demo">{{ t.demo_set }}</label><select id="demo" name="demo">
   {% for k, d in demos.items() %}<option value="{{ k }}">{{ t.demos.get(k, d[0]) }}</option>{% endfor %}</select></div>
  <div><label for="alpha2">{{ t.target }}</label><select id="alpha2" name="alpha">{% for a in alphas %}
   <option value="{{ a }}" {% if a == default_alpha %}selected{% endif %}>{{ '%g' % (a * 100) }}%</option>{% endfor %}
  </select></div></div>
 <button class="alt" type="submit">{{ t.demo_button }}</button>
</form>
{% if res %}
<div class="card"><h2 style="margin-top:0">{{ t.result }}: {{ t.demos.get(res.demo_key, res.files) if res.demo_key else res.files }}</h2>
 <div class="stats">
  <div class="stat"><b>{{ '{:,}'.format(res.cleared) }}</b><span>{{ t.cleared }} ({{ res.cleared_pct }})</span></div>
  <div class="stat"><b>{{ '{:,}'.format(res.review) }}</b><span>{{ t.review }}</span></div>
  <div class="stat"><b>{{ '{:,}'.format(res.unmatched) }}</b><span>{{ t.unmatched }}</span></div>
  <div class="stat"><b>₹{{ inr(res.itc_cleared) }}</b><span>{{ t.itc_cleared.format(total=inr(res.itc_total)) }}</span></div>
  <div class="stat"><b>₹{{ inr(res.itc_stake) }}</b><span>{{ t.itc_stake }}</span></div>
 </div>
 <p><small>{{ t.entries.format(n='{:,}'.format(res.n)) }}</small></p>
 <a href="{{ url_for('download', token=res.token) }}"><button type="button">{{ t.dl_excel }}</button></a>
 <a href="{{ url_for('download_csv', token=res.token, lang=lang) }}"><button type="button" class="alt">{{ t.dl_csv }}</button></a>
</div>
<div class="card promise"><b>{{ t.promise_h }}</b><p style="margin:6px 0 0">{{ t.promise.format(one_in=res.one_in,
 alpha=res.alpha, certified_on=res.certified_on) }}</p></div>
{% for code, v in res.checks %}<div class="card warn"><b>{{ t.warn_h }}</b> {{ t[code].format(**v) }}</div>{% endfor %}
{% for w in res.warnings %}<div class="card warn"><b>{{ t.masked }}</b> {{ w }}</div>{% endfor %}
{% if res.cleared %}<div class="card warn"><b>{{ t.caveat_b }}</b> {{ t.caveat }}</div>{% endif %}
<div class="card"><h3 style="margin-top:0">{{ t.sup_h }}</h3>
 <div class="scroll"><table><tr><th>{{ t.col_gstin }}</th><th class="num">{{ t.col_entries }}</th>
  <th class="num">{{ t.col_cleared }}</th><th class="num">{{ t.col_held }}</th><th class="num">{{ t.col_not2b }}</th>
  <th class="num">{{ t.col_stake }}</th></tr>
  {% for s in res.suppliers %}<tr><td>{{ s.supplier_gstin }}</td><td class="num">{{ s.entries }}</td>
   <td class="num">{{ s.cleared }}</td><td class="num">{{ s.held }}</td><td class="num">{{ s.not_in_2b }}</td>
   <td class="num">{{ inr(s.itc_at_stake) }}</td></tr>{% endfor %}</table></div>
 <p><small>{{ t.sup_note.format(k=res.suppliers|length, n=res.n_suppliers) }}</small></p>
</div>
<div class="card"><h3 style="margin-top:0">{{ t.held_h.format(k=res.held|length) }}</h3>
 {% if res.held %}<div class="scroll"><table><tr><th>{{ t.col_gstin }}</th><th>{{ t.col_inv }}</th><th>{{ t.col_date }}</th>
  <th class="num">{{ t.col_itc }}</th><th>{{ t.col_match }}</th><th>{{ t.col_why }}</th></tr>
  {% for r in res.held %}<tr><td>{{ r.supplier_gstin }}</td><td>{{ r.inv_no }}</td><td class="num">{{ r.inv_date }}</td>
   <td class="num">{{ inr(r.itc) }}</td><td>{{ r.gstr2b_inv_no }}</td><td class="why">{{ say(r['items']) }}</td></tr>{% endfor %}
 </table></div>{% else %}<p>{{ t.nothing_held }}</p>{% endif %}
</div>
{% if res.cleared_rows %}<div class="card"><details><summary><b>{{ t.cleared_h.format(k=res.cleared_rows|length) }}</b></summary>
 <div class="scroll"><table><tr><th>{{ t.col_gstin }}</th><th>{{ t.col_inv }}</th><th>{{ t.col_date }}</th>
  <th class="num">{{ t.col_itc }}</th><th>{{ t.col_match }}</th><th>{{ t.col_why }}</th></tr>
  {% for r in res.cleared_rows %}<tr><td>{{ r.supplier_gstin }}</td><td>{{ r.inv_no }}</td><td class="num">{{ r.inv_date }}</td>
   <td class="num">{{ inr(r.itc) }}</td><td>{{ r.gstr2b_inv_no }}</td><td class="why">{{ say(r['items']) }}</td></tr>{% endfor %}
 </table></div></details></div>{% endif %}
<p><small>{{ t.full_list }}</small></p>
{% endif %}
</main>
<script>function busy(f){var b=f.querySelector('button[type=submit]');b.disabled=true;b.textContent={{ t.working|tojson }};}</script>
</body></html>"""


def create_app(model: Path | str | None = None) -> Flask:
    if model is not None:
        rc.MODEL = Path(model)
    elif not rc.MODEL.exists() and (ROOT / rc.MODEL).exists():
        rc.MODEL = ROOT / rc.MODEL  # started from another folder: use the repository's model
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
    reports: OrderedDict[str, dict] = OrderedDict()  # token -> res, xlsx, csv per language

    def page(res=None, error=None, status=200, lang=None):
        lang = lang or _lang()
        other = next((x for x in T if x != lang), None)
        other_url = "" if other is None else (url_for("result", token=res["token"], lang=other) if res and res.get("token")
                                              else url_for("index", lang=other))
        alphas, default = _alphas(rc.MODEL)
        if isinstance(error, str):
            error = dict(text=error, detail="")
        html = render_template_string(PAGE, res=res, error=error, alphas=alphas, default_alpha=default, demos=DEMOS,
                                      t=T[lang], lang=lang, other=other, other_url=other_url, inr=why.inr,
                                      say=lambda items: why.render(items, lang))
        resp = app.make_response((html, status))
        resp.set_cookie("lang", lang, max_age=365 * 24 * 3600, samesite="Lax")
        return resp

    def alpha_from_form() -> float:
        try:
            return float(request.form.get("alpha", ""))
        except ValueError:
            raise ValueError("choose a target from the list") from None

    def finish(pr: Path, b2b: Path, alpha: float, work: Path, files: str, demo_key: str = "", shown=None):
        lang = _lang()
        names = {str(pr): ("pr", (shown or {}).get("pr", pr.name)), str(b2b): ("b2b", (shown or {}).get("b2b", b2b.name))}
        try:
            res, xlsx, csvs = _reconcile(pr, b2b, alpha, work, files)
            res["demo_key"] = demo_key  # a demo set's label is translated when the page is drawn
        except SystemExit as e:  # the tool's own error messages (missing columns, no header row, uncertified alpha)
            return page(error=friendly(str(e), names, lang), status=400)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
            return page(error=friendly(f"{type(e).__name__}: {e}", names, lang), status=400)
        if res["n"] == 0:
            return page(error=T[lang]["err_no_entries"].format(file=T[lang]["the_pr"].format(name=names[str(pr)][1])),
                        status=400)
        token = secrets.token_urlsafe(12)
        res["token"] = token
        reports[token] = dict(res=res, xlsx=xlsx, csv=csvs)
        while len(reports) > KEEP_REPORTS:
            reports.popitem(last=False)
        return page(res=res)

    @app.errorhandler(413)
    def too_large(_e):
        lang = _lang(form=False)
        return page(error=T[lang]["err_large"].format(mb=app.config["MAX_CONTENT_LENGTH"] // 2**20), status=413, lang=lang)

    @app.get("/")
    def index():
        return page()

    @app.get("/result/<token>")
    def result(token):
        if token not in reports:
            return redirect(url_for("index", lang=_lang()))  # the demo keeps only the last few runs
        return page(res=reports[token]["res"])

    @app.post("/run")
    def run_upload():
        work = Path(tempfile.mkdtemp(prefix="gstrecon_web_"))
        try:
            alpha = alpha_from_form()
            paths = {}
            t = T[_lang()]
            for field, stem in (("pr", "purchase_register"), ("b2b", "gstr2b")):
                f = request.files.get(field)
                if f is None or not f.filename:
                    return page(error=t["err_both"], status=400)
                ext = Path(f.filename).suffix.lower()
                if ext not in ALLOWED:
                    return page(error=t["err_type"].format(name=f.filename), status=400)
                name = secure_filename(f.filename) or f"{stem}{ext}"
                if Path(name).suffix.lower() != ext:
                    name = f"{stem}{ext}"
                (work / field).mkdir()  # one folder per file: two uploads with the same name cannot collide
                paths[field] = work / field / name  # the original name appears in the report's Summary sheet
                f.save(paths[field])
                if paths[field].stat().st_size == 0:
                    return page(error=t["err_empty"].format(name=f.filename), status=400)
            if paths["pr"].read_bytes() == paths["b2b"].read_bytes():
                return page(error=t["err_same"], status=400)
            if paths["pr"].suffix.lower() == ".json" or (paths["pr"].suffix.lower() in (".xlsx", ".xlsm")
                                                         and _looks_like_2b_excel(paths["pr"])):
                return page(error=t["err_swapped"].format(name=request.files["pr"].filename), status=400)
            meta = request.files.get("meta")
            if meta is not None and meta.filename:
                data = meta.read()
                for field in paths:  # next to each input, where the tool looks for it
                    (work / field / META_FILE).write_bytes(data)
            names = f"{request.files['pr'].filename} vs {request.files['b2b'].filename}"
            return finish(paths["pr"], paths["b2b"], alpha, work, names,
                          shown=dict(pr=request.files["pr"].filename, b2b=request.files["b2b"].filename))
        except ValueError as e:
            return page(error=friendly(str(e), {}, _lang()), status=400)
        finally:
            shutil.rmtree(work, ignore_errors=True)  # uploads and the CSV are deleted as soon as the run ends

    @app.post("/demo")
    def run_demo():
        key = request.form.get("demo", "demo")
        if key not in DEMOS:
            abort(400)
        label, pr, b2b = DEMOS[key]
        work = Path(tempfile.mkdtemp(prefix="gstrecon_web_"))
        try:
            return finish(ROOT / pr, ROOT / b2b, alpha_from_form(), work, label, demo_key=key)
        except ValueError as e:
            return page(error=friendly(str(e), {}, _lang()), status=400)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    @app.get("/download/<token>")
    def download(token):
        if token not in reports:
            abort(404)
        return send_file(io.BytesIO(reports[token]["xlsx"]), as_attachment=True, download_name="reconciliation_report.xlsx",
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    @app.get("/download/<token>/csv")
    def download_csv(token):
        if token not in reports:
            abort(404)
        lang = _lang()
        name = "reconciliation_report.csv" if lang == "en" else f"reconciliation_report_{lang}.csv"
        return send_file(io.BytesIO(reports[token]["csv"][lang]), as_attachment=True, download_name=name,
                         mimetype="text/csv")

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--model", default=None, help="model file (default models/recon_model.joblib)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    app = create_app(a.model)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"GST ITC reconciliation demo on {url} (local only; Ctrl+C to stop)")
    if not a.no_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=False)  # one run at a time (the tool prints to stdout)


if __name__ == "__main__":
    main()
