# A1 — integration status

Snapshot: 24 December 2026; initial integration candidate, not a final experiment report.

- Original implementation: Yahli's `6082e68211fd9c2264be98dcc8fca72a21b5c827`.
- Latest remote Yahli branch: `16bded05da19c59aa82a30db9176d7aee6795263`, preserved independently under `yahli_upstream/`; see [version provenance](UPSTREAM_VARIANTS.md).
- The BGU deployment integrates the approved two-file manifest and includes subsequent quality and compatibility fixes. See [integration provenance](INTEGRATION_SOURCE.txt).
- The latest reported local/cluster software check passed 17 tests. The real Train smoke rerun `25856178` was RUNNING at the most recent reported status.
- The 30-user Train pilot, validation-based selection, configuration freeze and final held-out run are not confirmed in this snapshot. Update this document and publish reviewed aggregate results only when verified.

The source files, test files, prompt configurations and BGU scripts are included. The earlier [status report](reports/status_he.md) and embedded Colab notebook describe the earlier development phase; they are not the current BGU experiment status. The notebook must not be used as a substitute for the integrated source.
