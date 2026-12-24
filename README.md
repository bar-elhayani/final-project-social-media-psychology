# TraitScope — Social Media Psychology

Final-year Data Engineering project · Ben-Gurion University of the Negev

We investigate how five continuous Big Five personality traits (O, C, E, A, N) can be inferred from social-media text, with an emphasis on reproducible comparison across methods and careful interpretation of psychological predictions.

## Goal

Reach personality-estimation quality similar to a strong large model (Claude Opus) with a cheaper model. The goal is
not to beat Opus. A1–A3 are candidates: one will be chosen on validation and compared with Opus and with our
supervisor's existing architecture. That comparison has not been run yet.

## Architectures

| Architecture | Owner | Approach | Entry point / results |
| --- | --- | --- | --- |
| A1 — Prompt Engineering & Evidence-Grounded Prediction | Yahli | Frozen Qwen3-4B, direct prediction, IPIP questionnaire and evidence-grounded profiles | [Code and runbook](architecture_1_prompt_engineering/README.md) · [Methods](architecture_1_prompt_engineering/reports/methods.md) · [Parallel source versions](architecture_1_prompt_engineering/UPSTREAM_VARIANTS.md) · [Status](architecture_1_prompt_engineering/RELEASE_STATUS.md) |
| A2 — Deep Fine-Tuning (Hierarchical Transformer) | Bar | Supervised hierarchical RoBERTa; frozen, partial fine-tuning and LoRA variants | [Code and runbook](architecture_2_deep_fine_tuning/README.md) · [Results](architecture_2_deep_fine_tuning/docs/architecture2_results.md) |
| A3 — Linear Probing | Menashko | Frozen Qwen3-4B representations across layers, Ridge regression and scientific controls | [Code and runbook](architecture_3_linear_probing/README.md) · [Results](architecture_3_linear_probing/docs/architecture3_final_results.md) · [Status](architecture_3_linear_probing/RELEASE_STATUS.md) |

## Results so far (held-out test, 171 users)

| Architecture | Macro Pearson | Macro Spearman | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| A1 — Prompting, C1 (preliminary, n=161) | 0.135 | — | 27.32 | — |
| A1 — Prompting, C2 (preliminary, n=100) | 0.163 | — | 28.19 | — |
| A2 — Fine-tuning (F1) | 0.158 | 0.161 | 25.84 | 30.21 |
| A3 — Linear probing | 0.208 | 0.209 | 26.09 | 30.20 |
| Train-mean baseline | — | — | 26.36 | 30.10 |

A1 numbers are partial, were run before validation selection and lock, and are not directly comparable with A2 and A3.
Associations are modest. A2 and A3 have not been compared with a paired test, so no winner is declared.

[Marathon presentation](docs/presentation/TraitScope_marathon.pptx)

## Shared benchmark

All three approaches use one PANDORA benchmark: 1,143 users (800 train / 172 validation / 171 held-out test), the team's common preprocessing and manifest contract. See the [shared benchmark index](shared_benchmark/README.md) for the protocol, source and privacy requirements. Run each architecture from its own directory with its own environment; identical contract snapshots are retained where required by that implementation. Do not generate an independent split.

## Other project work

- [Preliminary Opus experiments](research/opus_preliminary/README.md) — earlier group-level and extreme-group explorations, separate from A1–A3 and not part of their final comparison.
- [Source provenance](SOURCE_PROVENANCE.md) — original commits, deployment changes and scope of integration.
- [Release checklist](RELEASE_CHECKLIST.md) — integration status and outstanding verification.

## Reproducibility and responsible handling

The public repository contains code, configuration templates, synthetic tests, protocols and reviewed aggregate results only. Raw social-media posts, user names, user-level trait scores or predictions, private manifests, evidence quotes, checkpoints and credentials must remain in access-controlled storage. Aggregate reports are not clinical diagnoses or a substitute for psychological assessment.

The integration is a source-code reorganization, not a new experiment. Always report the actual validation/held-out chronology and distinguish completed experiments from pending results. Do not use one architecture's held-out results to tune another.
