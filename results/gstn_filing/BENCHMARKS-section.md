
### Part 11.5: real filing rates against the generator's assumptions (1 Dec 2026)
- **Source:** GSTN GST Statistics (gst.gov.in/download/gststatistics), GSTR-1 and GSTR-3B return-filing statistics.
  They are monthly by state, July 2017 to August 2026, as published by India Data Portal under ODC-By 1.0.
  - Downloaded by the authors; the portal served them to a plain request
    (`data/gstn_raw/`, commit 27ffbd4).
  - Computed by `scripts/gstn_filing_compare.py` into `results/gstn_filing/summary.json`.
  - Attribution: Goods and Services Tax Network, via India Data Portal (ODC-By 1.0).

| Quantity | Real (GSTN) | Generator (gst_recon v1.2) |
|---|---|---|
| GSTR-1 not filed (share of eligible taxpayers) | **1.3%** in the last 12 months; 10.4% averaged since Jul 2017 (22-26% in 2018-2020, 5.3% in 2022) | 6.5% habitual non-filers who omit 85% of their invoices, plus 1% random: **about 6.5% of invoices missing** |
| GSTR-1 filed after the due date | **35%** of eligible taxpayers (last 12 months) | **no late-reporting mechanism** (each year is reconciled as one batch) |
| GSTR-3B not filed / filed late | 1.7% / 16% (last 12 months); 4.3% not filed on average since 2017 | not modelled (3B does not enter GSTR-2B) |

- **How to read the numbers:**
  - **Taxpayer counts, not invoice counts.** Large suppliers, who issue most invoices, are likely to file on time more
    often, so the invoice-weighted share missing from GSTR-2B is probably lower than the taxpayer share. No public
    source gives the invoice-weighted figure.
  - **Non-filing.** The generator is more pessimistic than today (about 6.5% of invoices missing, against 1.3% of
    taxpayers not filing). It is close to the 2021-2022 level. For the risk bound this is the conservative side: more
    missing invoices means more chances of a wrong clearance.
  - **Late filing is what the generator leaves out.** A GSTR-1 filed after the cut-off reaches the *next* month's
    GSTR-2B, so in a monthly reconciliation the invoice is genuinely missing that month and must not be cleared.
    "Filed after the due date" (35%) overstates the shift, because returns filed a day or two late still make it into
    that month's GSTR-2B (it is generated on the 14th; GSTR-1 is due on the 11th). It is still the one real rate our
    benchmark does not cover.
- **Follow-up:** a pre-registered late-filer sensitivity run, below. The frozen headline results are unchanged.
