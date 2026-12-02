### Bulk run 2: reading (1 Dec 2026, pre-registered in NOTES "Real-data bulk run 2")
- **Scope:** the tables above come from run 2: 11 data sets, 10 seeds, frozen protocol, Kaggle kernel
  `gst-itc-recon-realbench2-b`. Run 1 (6 data sets) is kept in `results/realbench/summary.json`.
- **Reproduction check:** as pre-registered, the per-dataset arm, the exact-key baseline and the ceilings of the six
  run-1 data sets are identical to run 1. The pooled arm changed, because it now also trains on the five new data
  sets.
- **The guarantee overall holds:** 44 of 471 certified runs went over target (9.3%, against the 10% that delta = 0.1
  allows; binomial p = 0.71).
  - **OpenSanctions fails again** (24 of 87, 27.6%, p < 0.001), as in run 1. It is the only data set where the excess
    is significant.
  - Without OpenSanctions: 20 of 384 (5.2%).
  - Alaska camera is at 13.2% (5 of 38). That is above 10% but not significantly so (p = 0.33).
- **New data sets, highest automation within the bound (descriptive):**
  - FEBRL 4: 88.4% at 0% observed FCR, per-dataset model, 10 of 10 runs certified at every target from 5% to 0.5%.
    The exact key reaches 45.5% with 0.48% FCR.
  - MusicBrainz: 50.3% at a 5% target (1.42% FCR). Certified 9 of 10 at 1% with 44.2% automation. Exact key: 0%.
  - Alaska camera: 42.3% at a 2% target, pooled model. Alaska monitor: 19.3% at 5%, pooled model.
  - Alaska notebook (98 test records per run, 46% with no true partner, top-1 72.6%) and Amazon-Google never certify
    any target. The pipeline refers everything, so nothing is falsely cleared.
- **Pooled vs per-dataset:** neither arm dominates; which is better depends on the data set and the target.
  - Per-dataset is ahead on FEBRL 4 and MusicBrainz at every target.
  - Pooled is ahead on DBLP-ACM at 0.5% (82.3% vs 75.3%).
- No protocol change follows from these results. A fix for OpenSanctions would need its own pre-registered run.
