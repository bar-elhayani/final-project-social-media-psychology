# TraitScope — Social Media Psychology

Final-year Data Engineering project · Ben-Gurion University of the Negev

We investigate how five continuous Big Five personality traits (O, C, E, A, N) can be inferred from social-media text, with an emphasis on reproducible comparison across methods and careful interpretation of psychological predictions.

**Team:** Yahli Hadar, Roee Menashko, Bar Elhayani · **Supervisors:** Rami Puzis, Amit Avitan

## Research question

How well can Big Five traits (0–100) be estimated from a user's social-media text, and do different population groups
show different personality profiles? The group-level analysis is the end goal; the current stage validates the
methods at the single-user level, where questionnaire scores exist.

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

## Data

| Dataset | Size | Role |
| --- | --- | --- |
| PANDORA (Reddit) | 10,295 profiles, about 17.6M comments; 1,568 with all five trait scores | Accuracy evaluation |
| FND / TND (news spreaders) | 5,582 users (3,381 FND, 2,201 TND), 425,839 tweets | Planned group-level application; no questionnaire scores |

Benchmark construction: 1,568 users with all five scores, 1,424 without `description`-type labels, 1,143 after
filtering (non-English, short and deleted comments, duplicates, 41 personality-related communities, explicit score
mentions), with about 1,000 words per user. The split is at user level: 800 train, 172 validation, 171 test.

## How each approach works

- **A1 — Prompting.** No training on PANDORA. C1 scores the five traits directly from raw text. C2 first answers the
  IPIP-50 questionnaire from the text; an item without evidence receives the neutral answer 3. C3–C4 first extract
  evidence and build a profile, then score directly or through the questionnaire; C5 is an ablation.
- **A2 — Fine-tuning.** RoBERTa-base on chunks of up to 512 tokens, masked mean pooling per chunk, token-weighted
  aggregation per user, and a five-output regression head. Variants: F0 head only (5,381 trainable parameters), F1
  last two encoder blocks and head (14,181,125), F2 LoRA on all 12 blocks and head (300,293). Three seeds, early
  stopping on validation. F1 was selected on validation (Pearson 0.236; F0 0.225, F2 0.223; small differences, not
  tested for significance).
- **A3 — Linear probing.** Qwen3-4B stays frozen. Hidden states from layers 1, 9, 18, 27, 35 and 36 are pooled per
  user and a Ridge regression (13 values of alpha) is fitted on them.

## Results so far (held-out test, 171 users)

| Architecture | Macro Pearson | Macro Spearman | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| A1 — Prompting, C1 (preliminary) | 0.124 | — | 27.42 | — |
| A1 — Prompting, C2 (preliminary) | 0.108 | — | 28.38 | — |
| A2 — Fine-tuning (F1) | 0.158 | 0.161 | 25.84 | 30.21 |
| A3 — Linear probing | 0.208 | 0.209 | 26.09 | 30.20 |
| Train-mean baseline | — | — | 26.36 | 30.10 |

A1 numbers cover all 171 test users but were run before validation selection and lock, so they are preliminary.
Associations are modest. A2 and A3 have not been compared with a paired test, so no winner is declared.

### Pearson correlation per trait

| Method | O | C | E | A | N |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 C1 (preliminary) | 0.04 | 0.12 | 0.25 | 0.08 | 0.13 |
| A1 C2 (preliminary) | 0.08 | 0.17 | 0.12 | 0.13 | 0.05 |
| A2 F1 | 0.21 | 0.17 | 0.25 | 0.05 | 0.10 |
| A3 | 0.18 | 0.27 | 0.27 | 0.14 | 0.18 |

### A3 controls

- Train-label permutations (100): p = 0.0099.
- Pretrained versus random-weight Qwen, validation Pearson: 0.282 versus 0.153 (no direct significance test).
- Intermediate versus last layer, test Pearson: +0.060, paired permutation p = 0.031 before multiplicity correction.

## Limitations and next steps

- Errors are close to the train-mean baseline, so the methods are not suitable for individual assessment.
- PANDORA questionnaire sources and score types are not fully uniform.
- A3 figures are reported by the team; raw A3 run artifacts are not in this repository.
- Cost has not yet been measured consistently across methods.
- Next: paired tests between methods, the supervisor's architecture and Opus on the same benchmark, choosing one
  architecture on validation, then group-level analysis on FND/TND.

[Marathon presentation](docs/presentation/TraitScope_marathon.pptx)

## Shared benchmark

All three approaches use one PANDORA benchmark: 1,143 users (800 train / 172 validation / 171 held-out test), the team's common preprocessing and manifest contract. See the [shared benchmark index](shared_benchmark/README.md) for the protocol, source and privacy requirements. Run each architecture from its own directory with its own environment; identical contract snapshots are retained where required by that implementation. Do not generate an independent split.

## Other project work

- [Preliminary Opus experiments](research/opus_preliminary/README.md) — earlier group-level and extreme-group explorations, separate from A1–A3 and not part of their final comparison.
- [Source provenance](SOURCE_PROVENANCE.md) — original commits, deployment changes and scope of integration.
- [Release checklist](RELEASE_CHECKLIST.md) — integration status and outstanding verification.

## Reproducibility and responsible handling

The files on `main` contain code, configuration templates, synthetic tests, protocols and reviewed aggregate results only. Raw social-media posts, user names, user-level trait scores or predictions, private manifests, evidence quotes, checkpoints and credentials must remain in access-controlled storage. Aggregate reports are not clinical diagnoses or a substitute for psychological assessment.

The integration is a source-code reorganization, not a new experiment. Always report the actual validation/held-out chronology and distinguish completed experiments from pending results. Do not use one architecture's held-out results to tune another.
