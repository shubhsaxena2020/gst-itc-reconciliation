# Risk-aware GST input tax credit reconciliation

Under India's GST, a buyer may claim input tax credit only on invoices that its suppliers have reported in GSTR-2B,
so every month the purchase register is reconciled against GSTR-2B. This repository matches the two automatically
and decides, for every purchase entry, **CLEAR** (it agrees with GSTR-2B) or **REFER** (a person should check it).

The error that costs money is a *false clearance*: accepting an entry that has no genuine, agreeing GSTR-2B line.
Here that risk is an explicit setting. On reconciliations that were already checked by hand, a Learn-then-Test
procedure (Clopper–Pearson, fixed sequence) certifies the most lenient threshold whose false-clearance rate stays
below a target the firm chooses, with stated confidence. Everything uncertain is referred, largest credit first,
each with a plain-language reason.

**Paper under review, PSIT-CHE National Conference on GST 2.0, Dec 2026.**

## Headline results

All data are synthetic or public; no real GST filings were used.

| Check | Result |
|---|---|
| Year-long benchmark (200 suppliers, credit/debit notes, grouped and reused invoices), 30 untouched test seeds | Share of auto-cleared invoices that were real exceptions within target on all 30 seeds at every target from 0.5% to 5%; mean 0.25%, worst 0.38%; 97.6% of entries decided automatically |
| Matching quality (link F1) | 0.98, against 0.91 for rules with fuzzy matching and 0.95 for Fellegi–Sunter (Wilcoxon p = 1.9 × 10⁻⁹) |
| Month-level benchmark, high noise | 82.8% of invoices cleared, 0.027% wrongly, at a 0.1% target; fuzzy matching wrongly clears 4.93% |
| Stress tests | Holds at 1.5× discrepancy rates; fails at 3×, so the threshold is re-certified when the data change. With 35% of suppliers filing a month late, it held on 10 of 10 seeds (worst 0.50%) |
| 11 public real-record matching data sets, 10 runs each | 44 of 471 certified runs over target (9.3%, within the 10% that δ = 0.1 allows); the exception is a set of strongly dependent company records (27.6%). Details in `BENCHMARKS.md` |
| Demo month (`demo/`) | 433 of 524 entries cleared, 0 wrongly, against the answer key |

## Run the demo (Windows, 3 steps)

1. Install Python 3.13 from python.org.
2. In this folder run `powershell -ExecutionPolicy Bypass -File demo\run_demo.ps1`. The first run creates
   `.venv-model` and installs the pinned packages (`models/requirements-model.txt`; internet needed once).
3. Open `demo\report.csv` (the Excel report `demo\report.xlsx` opens by itself): CLEAR or REFER for every entry,
   the matched GSTR-2B invoice, a confidence and the reason.

Your own files: `python -m gstrecon.reconcile run --pr <purchase register.csv/xlsx> --b2b <GSTR-2B .json/.xlsx/.csv>
--out report.csv --xlsx report.xlsx`. The web version: `demo\run_web.ps1`. Re-certify the threshold on your own
reviewed months before relying on it.

## Reproduce

```
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt pytest
.venv\Scripts\python -m pytest                                  # test suite
.venv\Scripts\python -m gst_recon.run_experiments --workers 4   # the year-long study, every stage in order (about 1 h on 4 cores)
bash scripts/reproduce.sh                                       # tests, shipped model, demo, seed registry
```

`REPRODUCE.md` lists every study with its script, seeds and results folder. Seeds and splits are fixed before
training (`gst_recon/splits.json`); results are written to `results/` and never edited by hand. The pre-registration
notes that some scripts refer to (NOTES.md) are the authors' lab notebook, available on request.

## Layout

- `gstrecon/`: the reconciliation tool (ingest of portal and accounting exports, matching, risk control, reports, web UI)
- `gst_recon/`: the year-long study pipeline (generator, baselines, model, calibration, risk, evaluation)
- `scripts/`: experiments and benchmarks; `tests/`: test suite; `models/`: the shipped model
- `results/`: results of every study; `data/external/`: a public benchmark (MIT) used for external validation

## Authors

Shubh Saxena, Sugandhi Agarwal, Ajay Gupta, Anshiki Khare. Department of Computer Applications, PSIT College of
Higher Education, Kanpur.

## Licence

MIT (see `LICENSE`). Third-party data keep their own licences, listed in `BENCHMARKS.md` and `REPRODUCE.md`.
