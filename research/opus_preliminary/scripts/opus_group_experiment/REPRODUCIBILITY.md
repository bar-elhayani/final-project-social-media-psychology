# Reproducing the PANDORA Opus group-level (gender) experiment

This file explains how to rebuild and re-analyse the experiment reported in
`docs/opus_pandora_group_gender_experiment/README.md` (Hebrew). Everything here runs from the project root.
Nothing in this repository contains PANDORA text, usernames, participant-level labels, generated prompts or model outputs.

## 1. What is (and is not) in the repository

| In git | Purpose |
|---|---|
| `scripts/opus_group_experiment/*.py` | preparation, validation, execution wrapper, evaluation, statistics, comparisons, plots |
| `benchmark/configs/opus_group_gender_main_v1.json` | main configuration (seed 42, eligibility, cleaning, paths) |
| `benchmark/configs/opus_group_experiment_matrix_v1.json` | the 17 planned variants (only `main_v1`, `wc250`, `wc500`, `wc1000` and an exact repeat were executed) |
| `benchmark/configs/personality_subreddits_41_v1.json` | the 41 excluded personality subreddits |
| `benchmark/prompts/opus_zero_shot_group_v1.txt` | the group prompt TEMPLATE actually used (placeholders `{group_size}`, `{comments}`) |
| `benchmark/prompts/opus_zero_shot_group_separated_v1.txt` | template of an unrun variant |
| `benchmark/human_validation/` | blank protocol and annotation template (no annotation was done) |
| `scripts/opus_extremes_experiment/` (older commits) | original runner `run_opus_cli.py` and `build_zero_shot_prompts.py` (cleaning regex), reused unchanged |
| `docs/opus_pandora_group_gender_experiment/` | report, aggregate tables, figures |

**Deliberately NOT in git** (under the git-ignored `data/pandora/`, private): the PANDORA CSVs, the comment cache, the participant list,
`groups_private.jsonl` (group membership), `group_zeroshot_inputs.jsonl` (prompts with raw Reddit text), raw predictions, per-run analysis outputs.
Generated prompts are rendered from the templates plus real text, so they are never committed.

## 2. Requirements

* Python 3 with `numpy`, `pandas`, `matplotlib` (no scipy needed). The analysis was run with Python 3.10, numpy 2.2, pandas 2.3, matplotlib 3.10.
* Claude Code CLI (`claude`) logged in, only for the model-execution step. Executed runs reported CLI version 2.1.332.
* An independently obtained, authorised copy of PANDORA placed at `data/pandora/author_profiles.csv` and
  `data/pandora/all_comments_since_2015.csv` (paths are set in the config).

## 3. Pipeline and order

```bash
# 1. one streaming pass over the raw comments (read-only on the raw file) -> data/pandora/group_experiment/cache/
python3 scripts/opus_group_experiment/build_cache.py

# 2. main experiment: eligibility, selection of 200 m + 200 f, 40 groups of 10, text sampling (~100 words/user), prompts
python3 scripts/opus_group_experiment/prepare_groups.py            # run name main_v1 when nothing is overridden
python3 scripts/opus_group_experiment/validate_groups.py --run-name main_v1      # 10 checks incl. raw re-scan

# 3. word-count variants (and the other planned variants); each is prepared and validated, never executed
python3 scripts/opus_group_experiment/build_variants.py --only wc250,wc500,wc1000
python3 scripts/opus_group_experiment/cross_run_checks.py          # same groups/members, nesting 100 < 250 < 500 < 1000 words
```

The run directories are `data/pandora/group_experiment/runs/<run>/`. A run is never overwritten without `--overwrite`.
Key files per run: `group_zeroshot_inputs.jsonl` (private prompts), `group_reference_scores.json` (group mean of self-reported Big Five),
`baseline_constants.json`, `validation_report.json`, `run_manifest.json`, `funnel.json`.

### Seeds and variants
* Global seed 42 (selection, grouping, text sampling). `--sampling-seed N` changes only which comments are drawn; do not use `--seed` for repetitions.
* Word budgets per user: 100 (`main_v1`), 250 (`wc250`), 500 (`wc500`), 1000 (`wc1000`); complete comments only, nested budgets.
* The 17 planned variants are listed in the matrix file; the unrun ones are documented in the report as future work.

## 4. Validation and dry run (no model call)

```bash
python3 scripts/opus_group_experiment/validate_groups.py --run-name main_v1
python3 scripts/opus_group_experiment/run_experiment.py --run-name main_v1      # DRY RUN by default: prints number of calls and tokens
```

`run_experiment.py` refuses to run when validation did not pass, when the inputs hash differs from the manifest, or when the inputs contain scores.

## 5. Executing the model (the only paid step)

```bash
python3 scripts/opus_group_experiment/run_experiment.py --run-name main_v1 --limit 3 --execute      # optional 3-group pilot
python3 scripts/opus_group_experiment/run_experiment.py --run-name main_v1 --execute                # main run -> predictions/main_opus/
python3 scripts/opus_group_experiment/run_experiment.py --run-name main_v1 --tag rerun --execute    # exact repeat -> predictions/rerun_opus/
for r in wc250 wc500 wc1000; do python3 scripts/opus_group_experiment/run_experiment.py --run-name $r --execute; done
```

The wrapper calls the original, unchanged `scripts/opus_extremes_experiment/run_opus_cli.py`, which runs for every group

```
claude -p --model opus --tools "" --system-prompt <system> --no-session-persistence --strict-mcp-config --disable-slash-commands --output-format json
```
with the user prompt on stdin. No temperature option is exposed. `--model opus` is an alias; the default `--model` of the wrapper is `opus`.

**Resuming safely.** Predictions are append-only and keyed by group id. Re-running the same command skips groups that already have a prediction.
If the inputs hash differs from the one stored in `run_status.json` the wrapper stops; use a new `--tag` for a repetition.
A run is complete when `run_status.json` shows `status: complete` (40/40). Never delete or edit `predictions.jsonl` by hand.

## 6. Analysis from saved predictions (no model)

```bash
python3 scripts/opus_group_experiment/evaluate_groups.py --run-name main_v1 --predictions data/pandora/group_experiment/runs/main_v1/predictions/main_opus/predictions.jsonl
python3 scripts/opus_group_experiment/analyze_main_results.py --run-name main_v1
python3 scripts/opus_group_experiment/verify_openness_ci.py
python3 scripts/opus_group_experiment/analyze_sensitivity_v1.py --out-name sensitivity_analysis_final
python3 scripts/opus_group_experiment/audit_external_baseline.py
python3 scripts/opus_group_experiment/compare_runs.py --help       # paired comparison of two runs (refuses to overwrite)
python3 scripts/opus_group_experiment/plot_wordcount_sensitivity.py --help
```

The analysis scripts read predictions only, verify input hashes and refuse to overwrite existing outputs (use `--out-name` or a new output path).
Bootstrap/permutation procedures are seeded (default 42), so aggregate numbers should match the report up to Monte-Carlo noise
only if the same predictions are used.

## 7. Limits of reproducibility

* **Model provenance cannot be reconstructed.** Only the alias `opus` was recorded for the historical calls. A separate later call returned
  `canonicalModel: claude-opus-5-5`, which does not prove which model served those 200 calls (they spanned about 17.5 hours).
  The raw model text and per-call `modelUsage` were not saved; only parsed scores, token counts and cost. Re-running will not give identical outputs (no temperature control).
* The inputs can be rebuilt only from an authorised PANDORA copy. Rebuilding is deterministic given the same data, config and seeds, but the exact historical
  inputs are verified only through the stored SHA-256 hashes in the private run directories, which are not in git.
* The external-mean baseline uses labels of other PANDORA users (see report, section 13.1).
* Single text sample, single exact repeat (100 words only), 40 groups.
