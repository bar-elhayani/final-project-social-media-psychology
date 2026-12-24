# Architecture 3: final aggregate results (team report)

These numbers were reported by the team on 24 December 2026. The machine-readable run artifacts are not yet part of
this repository. No feature matrices or participant-level predictions or labels are published.

**Setup.** Frozen Qwen3-4B, layers 1, 9, 18, 27, 35, 36, Ridge regression with 13 alphas, 800 train / 172 validation
/ 171 test users, 100% coverage. The configuration was chosen on validation and locked before the test evaluation.
The A3 test was opened before A1 selection was complete; its results must not be used to tune A1.

| Validation configuration | Pearson | Spearman | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Last layer | 0.2532 | 0.2600 | 25.637 | 29.327 |
| Best shared layer (27) | 0.2618 | 0.2604 | 25.442 | 29.475 |
| Selected intermediate | 0.2809 | 0.2765 | 25.287 | 29.288 |
| **Selected per trait (primary)** | 0.2816 | 0.2769 | 25.268 | 29.279 |
| Train-mean baseline | - | - | 26.433 | 30.084 |

| Test (primary configuration) | Value | 95% CI (2,000 user bootstrap) |
| --- | ---: | --- |
| Macro Pearson | 0.2084 | [0.1446, 0.2685] |
| Macro Spearman | 0.2091 | [0.1441, 0.2704] |
| MAE (baseline 26.357) | 26.093 | [24.996, 27.174] |
| RMSE (baseline 30.103) | 30.196 | [29.069, 31.239] |

| Trait | Test Pearson | 95% CI |
| --- | ---: | --- |
| O | 0.1786 | [0.0313, 0.3147] |
| C | 0.2727 | [0.1222, 0.4188] |
| E | 0.2701 | [0.1267, 0.4065] |
| A | 0.1437 | [0.0027, 0.2841] |
| N | 0.1768 | [0.0249, 0.3233] |

Controls: label permutation p = 0.0099; random-weight Qwen validation Pearson 0.1529 (no direct significance test).
Intermediate layers against the last layer: +0.0602 macro Pearson, paired permutation p = 0.0312 (10,000
permutations, before any multiplicity correction). No proven error improvement over the baseline.
