# Architecture 3 results

> **Historical runbook or PREPARE snapshot.** See [current integration status](../RELEASE_STATUS.md) for the latest experiment/release status; the original instructions and PREPARE statements below are preserved for provenance. In the integrated repository, run from the architecture directory or deploy its contents to the approved independent cluster location.

**NOT RUN — PREPARE ONLY**

No real corpus acquisition, schema validation, candidate manifest creation, feature extraction, probe fitting, control run, precision diagnostic, validation result or held-out test has been performed. No scientific metrics, plots, confidence intervals, scores or predictions can be reported.

| Experiment | Software status | Real status |
|---|---|---|
| A3-L | Probe/search/metrics/report implemented | NOT RUN |
| A3-F | Locked intermediate/final comparator implemented | NOT RUN |
| A3-CS | Joint shuffle null and checkpoints implemented | NOT RUN |
| A3-CR | Random Qwen / approved Gaussian proxy implemented | NOT RUN |
| A3-B | Shared prediction and provisional feature adapters, constant baselines | NOT RUN; exact GTE and shared evaluator pending |
| A3-Q | Sequential precision diagnostic implemented | NOT RUN |
| Held-out | Separate bound approvals, selection lock and once-only marker | SEALED / NOT ACCESSED |

Team protocol reports 1,143 users (800 train, 172 validation, 171 test). These are documented benchmark counts, not A3 measurements. Historical planning estimates only: ~14.5 seconds/author, <4.5 GB allocated peak in earlier NF4 pilot on a GTX 1080 Ti; at that rate 972 train/validation users take ~3.9 hours of extraction and all 1,143 ~4.6 hours. Total float32 feature payload ~70.2 MB decimal (1,143 x 6 x 2,560 x 4), excluding model, dataset/cache, metadata, shuffles and controls. Time, disk, GPU/VRAM and coverage must be measured on authorized data and hardware.
