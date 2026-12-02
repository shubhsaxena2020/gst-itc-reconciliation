# Conference demo (offline, about 1 minute)

Right-click `run_demo.ps1` → *Run with PowerShell*, or from the repo folder:

```
powershell -ExecutionPolicy Bypass -File demo\run_demo.ps1
```

It reconciles one synthetic buyer-month (524 purchase-register entries, 500 GSTR-2B lines, high noise, GST-portal
column labels, dd-mm-yyyy dates), prints how many entries were cleared and how many of those were wrong (checked against
the generator's answer key), shows the top of the review queue, and opens the Excel report `report.xlsx` (Summary, CLEAR, REVIEW,
UNMATCHED sheets; `report.csv` if openpyxl is missing).

Expected with the shipped model (the re-tuned HGB, adopted 28 Nov 2026): 433 of 524 cleared (83%), 0 wrongly
cleared; all 74 genuine discrepancies sent for review. (The previous HGB configuration cleared 368, also 0 wrong; the
locally trained model of 27 Nov cleared 370. See NOTES.md, "hgb50-tool" and "Demo figure".)

Before the conference: run it once on the presentation laptop with the internet off. `make_demo.py` rebuilds the input
files if they are lost.
