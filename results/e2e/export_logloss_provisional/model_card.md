# Model card: GST ITC reconciliation pair scorer (exported by the e2e kernel)

**Chosen model:** `cat` with parameters `{"iterations": 382, "learning_rate": 0.07403957966614617, "depth": 4, "l2_leaf_reg": 4.146059182322339}`; calibration: platt.
**Decision rule:** the family with the lowest mean CV log-loss on training months (cat) replaces the current
HGB only if a one-sided paired t-test across seeds gives p < 0.05. Mean improvement 0.000513
(sd 0.000175), p = 0.0000 → promoted.

## Data
Synthetic buyer-months from the project's generator (high noise; valid GSTINs; GST 2.0 rates; seven discrepancy kinds).
Per seed: 25 training, 20 calibration, 20 test and 10 unlabelled grid months, generated independently. Exported model:
30 training months, 20 calibration months, 10 grid months from the reconcile tool's base seed.

## Features
29 pair features (GSTIN/PAN agreement and checksum repair, invoice-number agreement and similarity, amount/tax/rate
differences, document type and date, neighbourhood competition); see `gstrecon/features.py`.

## Candidate comparison (10 seeds; test months used once)
| Family | CV log-loss (mean ± sd) | Automation at α = 0.1% (%) | FCR at α = 0.1% (%) | Runs certified |
|---|---|---|---|---|
| hgb | 0.00420 ± 0.00032 | 84.2 ± 2.3 | 0.065 | 10 |
| lgbm | 0.00409 ± 0.00041 | 80.8 ± 13.1 | 0.053 | 10 |
| xgb | 0.00413 ± 0.00043 | 59.2 ± 40.8 | 0.052 | 7 |
| cat | 0.00397 ± 0.00038 | 84.9 ± 0.8 | 0.064 | 10 |
| lr | 0.00919 ± 0.00099 | 13.5 ± 28.5 | 0.022 | 2 |
| mlp | 0.00631 ± 0.00123 | 66.8 ± 27.4 | 0.037 | 9 |
| current HGB | 0.00448 ± 0.00037 | 84.3 ± 1.8 | 0.066 | 10 |

## Certified thresholds of the exported model (δ = 0.1)
{
 "0.01": 0.2321488349029203,
 "0.005": 0.2321488349029203,
 "0.001": 0.9993704324057296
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
 "rapidfuzz": "3.14.6",
 "catboost": "1.2.10"
}
