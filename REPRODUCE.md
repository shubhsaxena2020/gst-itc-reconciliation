# Reproducing the results

Every result and the tool's model come from files in this repository (the paper itself is under review and not included). This page
says how each was made, from which data, with which seeds and in which environment, and how to check it in one command.

## One command

```
bash scripts/reproduce.sh          # a few minutes on a laptop; exits non-zero on any failed check
```

It checks, in order: the test suite without the slow sweep tests; that the shipped model loads and reproduces its
Kaggle verification set (`scripts/verify_model.py --cross-platform`); the demo month (the tool clears 433 of 524
entries with 0 wrong against the answer key); and that no study's held-out months overlap another study's months
(`scripts/seed_registry.py`).

The experiments themselves ran on Kaggle CPU kernels (free; 4 cores, about 12 h limit). To re-run one, see the table
below; `scripts/kaggle_e2e.py` shows how a kernel is pushed and pulled.

## Environments

| Environment | Python | Pins | Used for |
|---|---|---|---|
| `.venv` | 3.12 | `requirements.txt` (+ pytest) | tests, experiments run locally, figures |
| `.venv-model` | 3.13 | `models/requirements-model.txt` (+ openpyxl, flask) | loading the shipped model (exported on Kaggle with these versions): the tool, the web demo, tool checks |
| Kaggle CPU image | 3.13 | scikit-learn 1.6.1 (logged in each `kaggle.log`) | every Kaggle study and the model export |

```
uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt pytest
uv venv --python 3.13 .venv-model && uv pip install --python .venv-model/Scripts/python.exe -r models/requirements-model.txt openpyxl flask
```

`verify_model.py` is exact on Linux; on Windows, floating-point library differences can move a score across a tree
split, so `--cross-platform` allows up to 0.2% flipped decisions (the shipped model flips none here).

## Data provenance

| Data | Where | Licence | Notes |
|---|---|---|---|
| Synthetic buyer-months | generated on the fly, `gstrecon/generate.py` | ours | deterministic per seed (a test checks byte-identical output across processes) |
| Demo month | `demo/` (seed 4242, high noise) | ours | answer key in `demo/answer_key.csv` |
| Real-file fixtures | `tests/fixtures/` (seed 4,242,424) | ours | portal JSON (v3, v4) and Excel layouts, Tally/Busy registers |
| External benchmark | `data/external/fuzzy-invoice-reconciliation/` | MIT (see its `LICENSE`, `SOURCE.txt`) | Kaggle dataset abishek9324/fuzzy-invoice-reconciliation; synthetic, built by someone else |
| BenchRec | read on Kaggle only (not in the repository) | CC BY 4.0 | Kaggle dataset benchmarkteam/benchrec-real-world-cash-reconciliation-dataset; real, anonymised bank reconciliation |

No real GST filing data is used anywhere.

## Studies, seeds and results

Seeds: study `s` uses generator seeds `base + 1000*s + offset + k` (training +0, calibration +300, test +600, grid
+900, k < number of months), unless noted. `python scripts/seed_registry.py` lists every range; a test checks that no
held-out range overlaps any other study.

| Study | Script | Kaggle kernel | Seed base (seeds) | Results | Used in |
|---|---|---|---|---|---|
| Main sweep, 3 noise levels | `scripts/sweep.py` | gst-itc-recon-sweep-v5 | 100,000 / 200,000 / 300,000 (10) | `results/runs/` | paper §6.1-6.3, tables, figures |
| Distribution shift | `scripts/sweep.py` | same | 900,000 (10) | `results/runs/` | paper §6.3 |
| Calibration size, clustering | `scripts/sensitivity.py` | gst-itc-recon-sensitivity | 1,200,000 (10) | `results/sensitivity/` | paper §6.3 |
| Trees vs logistic regression | `scripts/scorer_compare.py` | gst-itc-recon-scorers | 1,400,000 (10) | `results/scorer_compare/` | paper §6.4 |
| Messier books (x1-x3) | `scripts/messier.py` | gst-itc-recon-messier | 1,600,000 + 10,000k (10) | `results/messier/` | paper Table 9 |
| Hyper-parameters, delta | `scripts/tune.py` | gst-itc-recon-tuning | 1,800,000 (10) | `results/tuning/` | paper §6.4 |
| Feature-group ablation | `scripts/group_ablation.py` | gst-itc-recon-ablation | 2,000,000 (10) | `results/group_ablation/` | paper §6.4 |
| Six model families (e2e) | `scripts/e2e.py`, `e2e_rescore.py` | gst-itc-recon-e2e(-rescore) | 2,200,000 (10) | `results/e2e*/` | paper Table 8 |
| e2e, messier | `scripts/e2e.py --base 2300000` | gst-itc-recon-e2e-messier | 2,300,000 (5) | `results/e2e_messier/` | paper §6.4 |
| GST exact-key rule first | `scripts/gst_hybrid.py` | gst-itc-recon-gsthybrid | 2,500,000 (10) | `results/gst_hybrid/` | slide 17, summary |
| Extended features (fresh test) | `scripts/feature_ext.py` | gst-itc-recon-featext | test 6,100,000 (10) | `results/feature_ext/` | paper §6.4 (fresh months) |
| Two-stage scorer (fresh test) | `scripts/two_stage.py` | gst-itc-recon-twostage | test 6,400,000 (10) | `results/two_stage/` | NOTES |
| LightGBM confirmatory | `scripts/confirm.py` | gst-itc-recon-confirm | 7,000,000 (60) | `results/confirm/` | paper §6.4 |
| Re-tuned / monotone HGB, calibration | `scripts/hgb50.py` | gst-itc-recon-hgb50 | 8,000,000 (72) | `results/hgb50/` | paper §6.4, tool model |
| Wider search, more months | `scripts/hgb_v2.py` | gst-itc-recon-hgbv2-a/-b | 9,000,000 (64) | `results/hgb_v2/` | NOTES (neither arm passed) |
| Tool model export | `scripts/export_hgb50.py` | gst-itc-recon-export-hgb50 | 950,000 (one set) | `models/`, `results/export_hgb50/` | the tool |
| External benchmark (zero-shot) | `scripts/external.py` | local | 700,000 | `results/external.json` | paper Table 11 |
| Runtime, feature importance | `scripts/explain.py` | local | 800,000 | `results/explain.json` | paper §6.4 |
| BenchRec (30 seeds) | `scripts/benchrec_study.py` | gst-itc-recon-benchrec30 | model seeds 0-29 | `results/benchrec30/` | paper §6.5, slide 17 |
| Scale | `scripts/scale_bench.py` | gst-itc-recon-scale | 11 + n (timing) | `results/scale/` | README |

Every decision between models was pre-registered before its run in the authors' lab notebook (available on
request), with the Bonferroni level counting every earlier comparison.
