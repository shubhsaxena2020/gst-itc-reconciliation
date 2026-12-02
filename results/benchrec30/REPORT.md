# BenchRec side study (real anonymised bank cash reconciliation, CC BY 4.0)

Data: *BenchRec: A real-world cash reconciliation dataset* by benchmarkteam, Kaggle (https://www.kaggle.com/datasets/benchmarkteam/benchrec-real-world-cash-reconciliation-dataset), licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Not redistributed here; the numbers below are derived from it by `scripts/benchrec_study.py` (fields mapped to the pipeline, time split).

Entries: train 6,376, calibration 24,327, test 16,709 (time split; test = 2023). Test candidate recall 97.8%. 30 seeds.

| Policy | Runs certified | Automation (%) | FCR (%) |
|---|---|---|---|
| Rule: unique exact amount | - | 91.7 | 0.013 |
| Ours, certified α = 1% | 30/30 | 97.6 ± 0.1 | 0.379 (over target in 0) |
| Ours, certified α = 0.5% | 30/30 | 97.1 ± 0.1 | 0.200 (over target in 0) |
| Ours, certified α = 0.1% | 27/30 | 78.8 ± 32.1 | 0.032 (over target in 0) |
| Ours, certified α = 0.05% | 1/30 | 1.0 ± 5.7 | 0.001 (over target in 0) |
| Ours at the rule's own FCR (descriptive; threshold read off test) | - | 33.3 ± 18.6 | ≤ 0.013 |

**At matched error the simple rule clears more than our method on this dataset.**

**Hybrid: rule first, then the model on the residual (certificate on the combined policy)**

| Policy | Runs certified | Automation (%) | FCR (%) |
|---|---|---|---|
| Hybrid, certified α = 1% | 30/30 | 97.8 ± 0.0 | 0.429 (over target in 0) |
| Hybrid, certified α = 0.5% | 30/30 | 97.2 ± 0.1 | 0.238 (over target in 0) |
| Hybrid, certified α = 0.1% | 30/30 | 94.6 ± 0.8 | 0.035 (over target in 0) |
| Hybrid, certified α = 0.05% | 0/30 | 0.0 ± 0.0 | 0.000 (over target in 0) |
| Hybrid at the rule's own FCR (descriptive) | - | 91.7 ± 0.0 | ≤ 0.013 |

**At matched error the hybrid adds essentially nothing beyond the rule alone (1 entries, 0.01 percentage points).**

Reading: the certified thresholds are chosen on the calibration quarter and evaluated once on 2023; 'over target' counts seeds whose test FCR exceeded α. Runs that could not be certified clear nothing.
