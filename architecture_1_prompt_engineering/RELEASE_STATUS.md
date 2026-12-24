# A1 status (24 December 2026)

**In progress. No final prediction results yet.**

Preliminary Test results (24 December 2026, before selection and lock):

| Condition | n | Macro Pearson [95% CI] | MAE | Coverage |
| --- | ---: | --- | ---: | ---: |
| C1 direct | 171 / 171 | 0.124 [0.054, 0.192] | 27.42 | 100% |
| C2 questionnaire | 171 / 171 | 0.108 [0.037, 0.178] | 28.38 | 100% |

The train-mean baseline MAE on all 171 users is 26.36.

- Implementation and adaptation to the shared benchmark are complete.
- Train smoke job `25856178` failed the coverage and quote gates. Cause: stage P output was truncated at 600 tokens
  in C3/C4; stage E quotes were often longer than fifteen words.
- Fix: P limit raised to 1400, clearer quote instructions in `prompts/E.txt`, and a P repair message listing the
  required evidence IDs. Gate thresholds are unchanged. 20 tests pass.
- A new smoke run (job `25856820`) completed; its gate results are not yet reviewed here. A [preliminary C1/C2 run](preliminary/README.md) is complete.
- The 30-user pilot, validation selection, configuration freeze and final held-out run are not done.

Sources: Yahli's `6082e68` with BGU deployment changes ([provenance](INTEGRATION_SOURCE.txt)); Yahli's later
snapshot `16bded0` is kept under `yahli_upstream/` ([version notes](UPSTREAM_VARIANTS.md)).
