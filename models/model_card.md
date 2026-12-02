# Model card: GST ITC reconciliation pair scorer (exported by the e2e kernel)

**Chosen model:** `hgb` with parameters `{"learning_rate": 0.13453623138897747, "max_leaf_nodes": 22, "l2_regularization": 0.001967588408486994, "min_samples_leaf": 88}`; calibration: platt.
**Decision rule:** the family with the highest cross-validated certified automation at α = 0.1% on training months, among those whose CV false-clearance rate stays within target, replaces the current HGB only if a one-sided paired t-test across seeds gives p < 0.0083 (Bonferroni). CV log-loss is a diagnostic only.
Best candidate: hgb; mean gain 0.1223, p = 0.0950
→ not promoted by this 10-seed comparison; the re-tuned HGB was adopted after the pre-registered HGB-50 study (last section).

## Data
Synthetic buyer-months from the project's generator (high noise; valid GSTINs; GST 2.0 rates; seven discrepancy kinds).
Per seed: 25 training, 20 calibration, 20 test and 10 unlabelled grid months, generated independently. Exported model:
50 training months, 20 calibration months, 10 grid months from the reconcile tool's base seed.

## Features
29 pair features (GSTIN/PAN agreement and checksum repair, invoice-number agreement and similarity, amount/tax/rate
differences, document type and date, neighbourhood competition); see `gstrecon/features.py`.

## Candidate comparison (10 seeds; test months used once)
| Family | CV certified automation at α = 0.1% (%) | CV log-loss (mean ± sd) | Test automation at α = 0.1% (%) | Test FCR at α = 0.1% (%) | Runs certified |
|---|---|---|---|---|---|
| hgb | 53.0 | 0.00419 ± 0.00028 | 84.2 ± 2.3 | 0.065 | 10 |
| lgbm | 56.9 | 0.00405 ± 0.00036 | 80.8 ± 13.1 | 0.053 | 10 |
| xgb | 38.5 | 0.00409 ± 0.00037 | 59.2 ± 40.8 | 0.052 | 7 |
| cat | 47.4 | 0.00397 ± 0.00035 | 84.9 ± 0.8 | 0.064 | 10 |
| lr | 10.1 | 0.00955 ± 0.00171 | 13.5 ± 28.5 | 0.022 | 2 |
| mlp | 29.5 | 0.00648 ± 0.00203 | 66.8 ± 27.4 | 0.037 | 9 |
| current HGB | 44.7 | 0.00447 ± 0.00031 | 84.3 ± 1.8 | 0.066 | 10 |

## Certified thresholds of the exported model (δ = 0.1)
{
 "0.01": 0.49809361013960923,
 "0.005": 0.49809361013960923,
 "0.001": 0.9813067207298595
}

## Limitations
Trained and certified on synthetic data only; the guarantee holds for data resembling the calibration months, so
re-certify on a firm's own reviewed reconciliations (`python -m gstrecon.reconcile certify`, about 2.3/α reviewed
clearances). Entries of one month are not independent, so the bound is approximate. Not covered: imports, reverse
charge, amendments, multi-period carry-forward.

## Environment
{
 "numpy": "2.1.3",
 "pandas": "2.3.3",
 "scipy": "1.16.3",
 "scikit-learn": "1.6.1",
 "joblib": "1.6.0",
 "rapidfuzz": "3.14.6"
}

## How this configuration was chosen (HGB-50 study, adopted 28 Nov 2026)
The 10-seed comparison above kept the fixed HGB configuration. A pre-registered study (72 seeds, 50 training
months, Bonferroni over all 11 comparisons so far, level 0.00455) then found that HGB re-tuned per
dataset (Optuna, 12 trials, grouped 3-fold CV log-loss on the training months) clears more on the pre-registered metric:
CV certified automation at alpha = 0.1% 83.05% vs 80.32%,
p = 0.0015. On that study's held-out months: 84.12% vs
83.91% at alpha = 0.1% (not significant). This model applies the same
procedure to the tool's own months (50 training months, as in the study). See results/hgb50 and NOTES.md.
