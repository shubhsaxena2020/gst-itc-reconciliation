"""Write the conference demo files: one synthetic buyer-month (high noise) in GST-portal style CSVs.

purchase_register.csv  - the buyer's books (Indian dd-mm-yyyy dates)
gstr2b_B2B.csv         - the GSTR-2B B2B sheet with the portal's column labels
answer_key.csv         - the generator's ground truth (pr_row, gstr2b_row; -1 = no valid match), used only to score
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gstrecon.generate import make_case  # noqa: E402

out = Path(__file__).resolve().parent
c = make_case("demo", 4242, "high")
dmy = lambda s: pd.to_datetime(s).dt.strftime("%d-%m-%Y")  # noqa: E731
pd.DataFrame({"Supplier GSTIN": c.pr.supplier_gstin, "Invoice No.": c.pr.inv_no, "Invoice Date": dmy(c.pr.inv_date),
              "Document Type": c.pr.doc_type, "Rate (%)": c.pr.rate, "Taxable Value": c.pr.taxable,
              "IGST": c.pr.igst, "CGST": c.pr.cgst, "SGST": c.pr.sgst}).to_csv(out / "purchase_register.csv", index=False)
pd.DataFrame({"GSTIN of supplier": c.b2b.supplier_gstin, "Invoice number": c.b2b.inv_no, "Invoice Date": dmy(c.b2b.inv_date),
              "Document Type": c.b2b.doc_type, "Rate (%)": c.b2b.rate, "Taxable Value (₹)": c.b2b.taxable,
              "Integrated Tax(₹)": c.b2b.igst, "Central Tax(₹)": c.b2b.cgst, "State/UT Tax(₹)": c.b2b.sgst}
             ).to_csv(out / "gstr2b_B2B.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"pr_row": range(len(c.pr)), "gstr2b_row": c.pr.true_2b, "kind": c.pr.kind}).to_csv(out / "answer_key.csv", index=False)
print(f"wrote {len(c.pr)} register rows, {len(c.b2b)} GSTR-2B rows, answer key")
