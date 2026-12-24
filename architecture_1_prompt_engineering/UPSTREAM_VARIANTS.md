# Architecture 1 source variants

The active BGU deployment at the architecture root is the version used for the ongoing smoke job 25856178, with local fixes recorded in `INTEGRATION_SOURCE.txt`. The original source was Yahli's `6082e68211fd9c2264be98dcc8fca72a21b5c827`.

During integration, the live remote branch `yahli` had advanced to `16bded05da19c59aa82a30db9176d7aee6795263`. Its complete source directory is preserved verbatim as [`yahli_upstream/`](yahli_upstream/README.md). The newer branch includes an independent manifest adapter, questionnaire canonicalization/audit, optional batched GPU execution, a fast-mode validation configuration, prompts, tests and a separate Slurm runbook. It is not a replacement for the ongoing local BGU deployment and has not been validated by this integration against the current private run.

Do not combine divergent files, change the active source identity, or resume a run using a different variant. From the architecture root, use the BGU deployment's own setup, tests and scripts. For the Yahli branch implementation, change directory to `yahli_upstream/`, use its own setup and separate private output root, and explicitly set `BAR_REPO` to the approved A2 directory (which contains `src/benchmark/contract.py`). Test and approve any future change before real execution. Neither parallel implementation is selected using held-out test outcomes.

Only source, configs, synthetic tests and documentation are included; the redundant release ZIP from the upstream branch is intentionally omitted.
