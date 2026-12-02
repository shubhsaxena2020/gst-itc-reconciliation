"""BPI Challenge 2019 (van Dongen, 4TU.ResearchData, CC BY 4.0, doi:10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1):
stream the XES log into two small tables for scripts/realbench.py.

  bpi_items.csv     one row per purchase-order line (case): case, vendor, company, item category / type, document
                    type, spend area, created (first 'Create Purchase Order Item' timestamp, else first event), amount
                    (net worth at creation)
  bpi_invoices.csv  one row per 'Record Invoice Receipt' event: case (ground truth only), vendor, company, amount, time;
                    plus vendor_invoice_time (the case's 'Vendor creates invoice' event nearest before it, if any)

Usage: python scripts/bpi2019_extract.py <BPI_Challenge_2019.xes> <out dir>
"""
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

CASE_KEYS = ["concept:name", "Vendor", "Company", "Item Category", "Item Type", "Document Type", "Spend area text",
             "Sub spend area text", "Goods Receipt", "GR-Based Inv. Verif."]


def main(xes, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fi = open(out / "bpi_items.csv", "w", newline="", encoding="utf-8")
    fv = open(out / "bpi_invoices.csv", "w", newline="", encoding="utf-8")
    wi, wv = csv.writer(fi), csv.writer(fv)
    wi.writerow(["case", "vendor", "company", "item_category", "item_type", "doc_type", "spend_area", "sub_spend_area",
                 "goods_receipt", "gr_based_iv", "created", "amount", "n_events"])
    wv.writerow(["case", "vendor", "company", "amount", "time", "vendor_invoice_time"])
    n = 0
    for ev, el in ET.iterparse(xes, events=("end",)):
        tag = el.tag.split("}")[-1]
        if tag != "trace":
            continue
        attrs = {c.get("key"): c.get("value") for c in el if c.tag.split("}")[-1] != "event"}
        events = []
        for e in el:
            if e.tag.split("}")[-1] != "event":
                continue
            d = {c.get("key"): c.get("value") for c in e}
            events.append(d)
        create = [e for e in events if e.get("concept:name") == "Create Purchase Order Item"]
        first = create[0] if create else (min(events, key=lambda e: e.get("time:timestamp", "")) if events else {})
        wi.writerow([attrs.get("concept:name"), attrs.get("Vendor"), attrs.get("Company"), attrs.get("Item Category"),
                     attrs.get("Item Type"), attrs.get("Document Type"), attrs.get("Spend area text"),
                     attrs.get("Sub spend area text"), attrs.get("Goods Receipt"), attrs.get("GR-Based Inv. Verif."),
                     first.get("time:timestamp"), first.get("Cumulative net worth (EUR)"), len(events)])
        vci = sorted(e.get("time:timestamp") for e in events if e.get("concept:name") == "Vendor creates invoice")
        for e in events:
            if e.get("concept:name") == "Record Invoice Receipt":
                t = e.get("time:timestamp")
                before = [x for x in vci if x <= t]
                wv.writerow([attrs.get("concept:name"), attrs.get("Vendor"), attrs.get("Company"),
                             e.get("Cumulative net worth (EUR)"), t, before[-1] if before else ""])
        el.clear()
        n += 1
        if n % 50000 == 0:
            print(n, "cases", flush=True)
    fi.close(); fv.close()
    print("done", n, "cases")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
