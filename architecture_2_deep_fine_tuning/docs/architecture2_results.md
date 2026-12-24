# TraitScope Architecture 2: final experiment results

Hierarchical RoBERTa-base regression of Big Five scores from Reddit text, evaluated on the shared PANDORA
benchmark. This document reports the nine validation runs, the model selection, one held-out test evaluation
and its statistical analysis. All numbers come from aggregate summaries; no participant-level data is stored
in the repository. Machine-readable results are in `benchmark/experiments/architecture2/`.

## 1. Summary

- Three variants were compared on the validation split with three seeds each: F0 (frozen encoder), F1 (last two
  encoder blocks trained) and F2 (LoRA). F1 had the highest validation macro Pearson on every seed and on the
  mean (0.2355 against 0.2246 for F0 and 0.2233 for F2).
- F1 was selected on validation only. The checkpoint prespecified for the final test was F1 seed 42, best
  epoch 3. It was evaluated once on the 171 test users.
- Test macro Pearson is 0.158 (95% bootstrap CI 0.085 to 0.229). The association is positive and significant by a
  permutation test (p about 0.00005). Openness and Extraversion remain significant after Holm correction.
- Against a baseline that predicts the training mean, macro MAE improves by 0.52 points (about 2.0%) and macro
  RMSE is 0.11 points worse. Neither difference is statistically significant.
- Performance is modest. The differences among F0, F1 and F2 are small, are not tested for significance and
  should not be read as established.

## 2. Architecture and motivation

The task is user-level regression of five trait scores (O, C, E, A, N) on a 0 to 100 scale, not classification.
Each user is represented by many short Reddit comments, so the model has to turn a long, multi-document input
into one prediction.

Pipeline: Reddit comments, RoBERTa tokenization, lossless chunking (at most 512 tokens per chunk), a shared
RoBERTa-base encoder, masked mean pooling over content tokens, content-token-weighted aggregation across a
user's chunks, LayerNorm, Dropout, and a Linear head producing five scores in O, C, E, A, N order.

| Variant | Trainable part | Trainable parameters |
|---|---|---:|
| F0 | head only (encoder frozen) | 5,381 |
| F1 | last two encoder blocks and head | 14,181,125 |
| F2 | LoRA on query and value of all 12 blocks (r=8, alpha=16, dropout 0.05) and head | 300,293 |

Motivation: F0 measures what a frozen general-purpose encoder already carries about personality. F1 and F2 ask
whether adapting the encoder helps, at two very different costs (a few million trained weights in two blocks
against a small low-rank adapter in every block).

## 3. Benchmark

The shared protocol is described in `docs/pandora_benchmark_protocol.md`. In short: PANDORA users with all
five Big Five scores, English comments, duplicate removal, leakage filtering, 41 subreddits excluded, and 900 to
1,100 selected words per user. The approved manifest (SHA-256 `2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962`)
has 1,143 users: 800 train, 172 validation, 171 test. All nine runs used the same manifest, splits, tokenizer
identity and pretrained weights; the runs check this automatically (section 10).

Known limitations of the labels: scores come from different questionnaires and mix raw scores with
percentiles, and the trait direction of each questionnaire was not independently verified.

## 4. Training configuration

Identical for all variants except the learning rates of the trained encoder parts.

| Setting | Value |
|---|---|
| Loss | user-level MSE on the five scores |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rates | head 0.001; F1 encoder 2e-5; F2 LoRA 1e-4 |
| Batch | physical 8 users, gradient accumulation 2, effective 16 |
| Precision | FP32 |
| Epochs | at most 10, early stopping patience 3, min delta 0.0001 |
| Selection metric | validation macro Pearson |
| Seeds | 42, 43, 44 |
| Hardware | NVIDIA GeForce RTX 4090 (BGU Slurm cluster) |
| Software | Python 3.13.18, PyTorch 2.14.1+cu126, CUDA 12.6, Transformers 5.27.1, PEFT 0.22.0, driver 595.58.03 |

## 5. Validation comparison (nine runs)

Computed from the nine `summary.json` files by `src/finetune/validation_comparison.py`; no value is typed in by
hand. The script first checks that every run is complete and consistent: the nine expected runs exist, history
epochs run 1 to n exactly once and match `sessions.jsonl`, the best epoch is the maximum of the history, the
stopping rule follows patience and the epoch limit, optimizer steps equal 50 per epoch, no optimizer step was
skipped, validation coverage is 172 of 172, parameter counts and configuration match the plan, and manifest,
tokenizer, weights and environment are identical across runs.

Validation macro Pearson by seed (sample SD, n - 1, over the three seeds):

| Variant | Seed 42 | Seed 43 | Seed 44 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| F0 | 0.216623 | 0.231304 | 0.225743 | 0.224557 | 0.007412 |
| F1 | 0.227410 | 0.244917 | 0.234211 | 0.235513 | 0.008826 |
| F2 | 0.214654 | 0.236251 | 0.218990 | 0.223298 | 0.011425 |

Means over seeds of the other macro metrics (MAE and RMSE in score points):

| Variant | Pearson | Spearman | MAE | RMSE |
|---|---:|---:|---:|---:|
| F0 | 0.2246 | 0.2182 | 26.103 | 30.073 |
| F1 | 0.2355 | 0.2307 | 25.658 | 29.697 |
| F2 | 0.2233 | 0.2215 | 26.420 | 30.557 |

Mean Pearson per trait:

| Trait | F0 | F1 | F2 |
|---|---:|---:|---:|
| O | 0.2384 | 0.2600 | 0.2408 |
| C | 0.2315 | 0.2350 | 0.1959 |
| E | 0.3115 | 0.3110 | 0.2959 |
| A | 0.2165 | 0.2214 | 0.2264 |
| N | 0.1249 | 0.1501 | 0.1575 |

Per-run details:

| Run | Best epoch | Epochs run | Optimizer steps | Skipped steps | Coverage | Peak allocated (GiB) | Training time (s) | Seconds per epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F0 seed 42 | 6 | 9 | 450 | 0 | 100% | 1.019 | 116.8 | 12.98 |
| F0 seed 43 | 3 | 6 | 300 | 0 | 100% | 1.020 | 77.6 | 12.93 |
| F0 seed 44 | 4 | 7 | 350 | 0 | 100% | 1.003 | 91.0 | 13.00 |
| F1 seed 42 | 3 | 6 | 300 | 0 | 100% | 2.515 | 96.9 | 16.15 |
| F1 seed 43 | 3 | 6 | 300 | 0 | 100% | 2.635 | 96.4 | 16.07 |
| F1 seed 44 | 5 | 8 | 400 | 0 | 100% | 2.578 | 130.4 | 16.30 |
| F2 seed 42 | 4 | 7 | 350 | 0 | 100% | 8.320 | 178.6 | 25.51 |
| F2 seed 43 | 6 | 9 | 450 | 0 | 100% | 8.565 | 230.3 | 25.59 |
| F2 seed 44 | 5 | 8 | 400 | 0 | 100% | 8.320 | 250.7 | 31.34 |

Seed 44 of F1 is described in section 9.

## 6. Model selection

F1 is selected because it has the highest validation macro Pearson for each of the three seeds and the highest
mean. The selection used the validation split only. The consistent ordering over three seeds is supporting
evidence, not a significance test: the F1 advantage over F0 is about one sample SD of the seed variation, and
the F0 and F2 means are practically equal. The checkpoint for the final test was fixed before the test was
opened: **F1 seed 42, best epoch 3**. Seed 43 had the highest single F1 score, but choosing it afterwards would
be a retrospective selection and was not done.

## 7. Final test results

Job 25793660 evaluated F1 seed 42 (best epoch 3) once on the 171 test users with 100% coverage. The statistical
analysis recomputes every metric from the stored predictions and reproduces the recorded values: the 12
correlations (macro and per trait) agree to 1.4e-16 and the 24 score-scale metrics (macro and per-trait MAE and
RMSE, and the training-mean baseline) to within 2.1e-6 (tolerance 1e-5, because the recorded baseline was
computed from float32 training means). It also checks that the test summary carries the approved manifest
hash and that its number of evaluated users and coverage match the 171 matched predictions.

Macro metrics with 95% percentile bootstrap intervals (20,000 user-level resamples):

| Metric | Estimate | 95% bootstrap CI |
|---|---:|---|
| Pearson | 0.1580 | [0.0850, 0.2287] |
| Spearman | 0.1606 | [0.0874, 0.2304] |
| MAE | 25.836 | [24.697, 26.979] |
| RMSE | 30.208 | [29.015, 31.340] |
| Baseline MAE | 26.357 | [25.291, 27.421] |
| Baseline RMSE | 30.103 | [29.049, 31.105] |
| MAE difference (model minus baseline) | -0.522 | [-1.153, 0.122] |
| RMSE difference (model minus baseline) | 0.105 | [-0.522, 0.743] |

Differences are model minus baseline; negative is better for MAE and RMSE. The baseline predicts the mean
training score of each trait. Pearson is undefined for the baseline because its predictions are constant.

Per trait (permutation p-values from 20,000 permutations; Holm correction over the five traits):

| Trait | Pearson | 95% CI | Spearman | MAE | Baseline MAE | RMSE | Baseline RMSE | p (permutation) | p (Holm) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| O | 0.2115 | [0.0778, 0.3364] | 0.2164 | 20.50 | 21.33 | 25.91 | 25.50 | 0.0052 | 0.0208 |
| C | 0.1739 | [0.0147, 0.3291] | 0.1891 | 27.30 | 28.10 | 31.42 | 31.80 | 0.0235 | 0.0705 |
| E | 0.2517 | [0.1098, 0.3890] | 0.2437 | 24.97 | 25.89 | 29.77 | 29.92 | 0.0009 | 0.0047 |
| A | 0.0521 | [-0.1056, 0.2040] | 0.0345 | 27.34 | 27.14 | 31.25 | 30.61 | 0.4982 | 0.4982 |
| N | 0.1009 | [-0.0520, 0.2499] | 0.1194 | 29.07 | 29.32 | 32.70 | 32.69 | 0.1890 | 0.3781 |

Reading: the association between predictions and scores is positive and significant (macro Pearson permutation
p about 0.00005). Openness and Extraversion remain significant after Holm correction. Conscientiousness is
nominally significant but not after correction. Agreeableness and Neuroticism are not distinguishable from
zero. The MAE improvement is small (p about 0.11 for the paired comparison with the baseline) and the RMSE is
slightly worse than the baseline (p about 0.75); neither difference is significant. The model captures a
modest rank and linear association but does not reduce squared error relative to the mean predictor.

## 8. Computational efficiency

Training measurements on one RTX 4090, means over the three seeds of each variant:

| Variant | Trainable parameters | Mean peak allocated (GiB) | Mean peak reserved (GiB) | Mean seconds per epoch | Mean best epoch |
|---|---:|---:|---:|---:|---:|
| F0 | 5,381 | 1.014 | 2.646 | 12.97 | 4.33 |
| F1 | 14,181,125 | 2.576 | 5.387 | 16.17 | 3.67 |
| F2 | 300,293 | 8.402 | 17.497 | 27.48 | 5.00 |

Peak allocated memory is the PyTorch allocator maximum during training; reserved memory includes allocator
overhead. These are different from the feasibility-job figures (peak reserved: F0 2.11 GiB, F1 4.64 GiB,
F2 15.86 GiB), which come from a deliberately extreme synthetic case (8 chunks per user, physical batch 8, FP32)
and are not production training measurements. F2 needs about eight times the allocated memory of F0 and about
twice the time per epoch of F0 because adapters sit in every block and activations must be stored through
the whole encoder; F1 stores activations only for the last two blocks.

## 9. Interruption of one run

F1 seed 44 (job 25791917) stopped with an unspecified CUDA launch failure in epoch 4. It was resumed as job
25792543 from the checkpoint written at the end of epoch 3, on a different RTX 4090 node. The final history holds
epochs 1 to 8 exactly once and 400 optimizer steps (8 epochs times 50), which the comparison script verifies.
The run is included in the results. The job table is in `benchmark/experiments/architecture2/slurm_jobs.json`.

## 10. Statistical analysis

Implemented in `src/finetune/heldout_analysis.py` (NumPy only) with synthetic tests in
`tests/finetune/test_heldout_analysis.py`.

- A macro correlation is undefined if any of the five trait correlations is undefined, as in the benchmark
  metrics; it is never averaged over fewer traits. Undefined bootstrap draws are counted and excluded, and an
  undefined observed correlation gets no permutation p-value. None occurs in this test set (0 undefined draws).
- Inputs are validated: the manifest is loaded with the expected hash and approved status; the predictions
  file must hold exactly 171 unique, finite, five-value predictions whose set of users equals the test split.
- Baseline means come from the 800 training users only.
- Bootstrap: 20,000 user-level resamples (seed 20261222), each resample draws whole users so the five traits
  stay paired; percentile 2.5 and 97.5 intervals; Spearman ties are recomputed in each resample.
- Permutation tests: 20,000 two-sided permutations (seed 20261223) that shuffle whole prediction vectors among
  users with targets fixed; p = (extreme + 1) / (N + 1); Holm correction over the five traits. The paired
  comparison with the baseline swaps the model and baseline loss contributions within each user.
- The intervals and tests are conditional on the selected checkpoint and the 171-user test cohort. They do not
  capture seed variability, checkpoint selection or split variability.

An earlier independent implementation gave the same estimates and intervals. Permutation p-values differ in the
third decimal (for example the Holm-adjusted p of Openness is 0.0208 here and 0.0234 there; Conscientiousness
0.0705 against 0.0678), because the two implementations draw different random permutations and the Monte Carlo
error of 20,000 permutations is of this size. No conclusion changes. The paired MAE p-value is 0.113 against
about 0.116, and the RMSE p-value 0.749 against about 0.748.

## 11. Limitations

- One cohort, one split, one test evaluation of one checkpoint; three seeds on validation only.
- The F0, F1 and F2 differences are small and were not tested for significance.
- Labels mix questionnaires and score types; trait direction per questionnaire is unverified.
- Predictions are shrunk toward the mean, so correlation is modest and RMSE does not beat the baseline.
- Provenance: every summary records `git_commit: unknown` because the cluster copy was transferred without git
  metadata, so the training runtime itself did not record the commit. After the experiments, Slurm CPU job
  25794643 (22 December 2026, node ise-cpu128-11, COMPLETED, exit code 0:0) compared the SHA-256 of 62 files of
  the cluster code copy with commit `0aec967ab02270bc8b12bc20437d5eeba2b51541` and reported `MATCH: all 62
  files`. This shows that the cluster files matched that commit at the time of the verification; it is not a
  runtime record. Details are in `benchmark/experiments/architecture2/README.md`.
- Data governance: the PANDORA terms of use ask users to check through the Reddit API whether content was
  removed. That check has **not** been done and remains an open issue to discuss with the supervisor.
- A training epoch uses 50 optimizer steps; early stopping patience of 3 with a noisy validation score means the
  best epoch varies between seeds (3 to 6).

## 12. Comparing with the other architectures

A teammate can compare under identical conditions by following these rules from the protocol:

1. Load the same approved manifest (hash above) with `src.benchmark.contract.load_manifest`, and use its
   segments and splits without re-filtering.
2. Choose models on validation only; report macro Pearson, Spearman, MAE and RMSE, plus coverage over all
   users of the split.
3. Predict the 171 test users once, with five-value vectors in O, C, E, A, N order, and run
   `python -m src.finetune.heldout_analysis` on their predictions to get the same intervals and tests
   (for the paired baseline comparison the same training-mean baseline is used).
4. Report seeds and any truncation of text. A comparison between architectures on this test set needs a paired
   test on the same users; the bootstrap here treats each architecture separately.

## 13. Software verification

The final independent test run on the Mac with the real pinned RoBERTa artifacts discovered 329 tests: 316
passed, 13 were skipped for hardware reasons and none failed. The cluster feasibility job (25791508) passed
284 of 292 tests with 8 MPS skips on CUDA.

## 14. Reproduction

See `benchmark/experiments/architecture2/README.md` and `src/finetune/README.md`.
