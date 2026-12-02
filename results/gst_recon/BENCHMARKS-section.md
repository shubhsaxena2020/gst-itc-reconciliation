### Late filing: does the bound survive invoices that reach GSTR-2B a month late? (1 Dec 2026, pre-registered)
- **Setup:** frozen pipeline (models, calibrators and thresholds of the Part 10 run); monthly reconciliation batches;
  generator option `LATE_FILER_SHARE` (late filers' invoices reach the next month's GSTR-2B); test seeds 1-10.
- **Source:** `results/gst_recon/late_filer_sensitivity.json` (`gst_recon/late_filer_sensitivity.py`).
- The 35% setting is the real GSTR-1 late-filing rate among taxpayers (GSTN, last 12 months). It is a stress test:
  that rate counts taxpayers and any lateness, while invoice-weighted, past-the-cut-off lateness is lower.

Rupee-weighted model at alpha = 1%:

| Late-filer share | Entries that became timing exceptions, per seed | Risk, mean / max | Seeds over 1% | Coverage | Strict risk | Wrongly cleared / seed | Link F1 |
|---|---|---|---|---|---|---|---|
| 0 (monthly batches only) | 33 | 0.26% / 0.35% | 0 of 10 | 98.2% | 0.33% | 12.5 | 0.983 |
| 0.10 | 522 | 0.27% / 0.35% | 0 of 10 | 98.4% | 0.34% | 11.8 | 0.983 |
| **0.35** | **1,843** (about a third of entries) | **0.32% / 0.50%** | **0 of 10** | 98.8% | 0.40% | 10.2 | 0.980 |

- **Reading (pre-registered criteria): the bound holds and so does automation, at every share.**
  - The risk does rise with lateness: the worst seed goes from 0.35% to 0.50%. It stays below 1% on every seed.
  - Coverage rises slightly. An entry whose invoice is not in this month's GSTR-2B usually has no candidate there,
    so it is resolved, correctly and confidently, as missing.
  - Wrongly cleared exceptions per seed fall, because fewer same-month siblings compete for the remaining lines.
  - The plain model behaves the same way (0.30% / 0.47% at 0.35).
- **Caveat:** the threshold sits at the grid floor (0.5) here, as in the Part 10 run. These results say the frozen
  certification survives late filing on this benchmark; they do not test a threshold that binds.
