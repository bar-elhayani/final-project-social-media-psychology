# A3 — integration status

Snapshot: 24 December 2026; initial integration candidate.

- Original branch source: Menashko's `6ff22f7cb506b260c2936bedf7eb8193dc897c79`.
- This snapshot includes the local BGU compatibility, deterministic serial extraction and authorization/recovery changes described in [deployment patch notes](BGU_PATCH_NOTES.md).
- The team has reported completion of the experiment. The authoritative final aggregate result artifacts have not yet been attached to this integration candidate; do not infer or invent values. The original [PREPARE results document](docs/architecture3_results.md) is retained below as historical context, not a current status report.
- Before final publication, import the verified aggregate validation results, selection, controls, held-out evaluation and confidence intervals (if produced) together with the actual run provenance. Do not import feature matrices, user-level predictions/labels or private approvals.
- Preserve the recorded early-held-out authorization chronology and the failed attempt/recovery. The original team-wide test-opening order was not followed for A3; held-out values must not influence A1 or other model selection.
