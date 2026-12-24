# Group-level (gender) zero-shot experiment: preparation, sensitivity variants, evaluation

Status: the experiments `main_v1` (+ exact repeat `rerun`), `wc250`, `wc500` and `wc1000` have been run and analysed (see
`docs/opus_pandora_group_gender_experiment/`). The other prepared variants of the matrix were built and validated but **not run**.
The original experiment in `scripts/opus_extremes_experiment/` and its outputs are untouched (the original runner is reused unchanged).
Step-by-step reproduction: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Pipeline
| Step | Script | Output |
|---|---|---|
| 1 | `build_cache.py` | one pass over the 5.6GB comments file (about 1 min) -> `data/pandora/group_experiment/cache/` |
| 2 | `prepare_groups.py` | one prepared experiment = one directory `runs/<name>/` (never overwritten without `--overwrite`) |
| 2b | `build_variants.py` | builds every experiment of `benchmark/configs/opus_group_experiment_matrix_v1.json` and writes `runs/experiment_plan.json` |
| 3 | `validate_groups.py --run-name X` | 10 checks incl. an independent re-scan of the raw CSV -> `validation_report.json` |
| 3b | `cross_run_checks.py` | stable ids/membership, nesting of group sizes and of comment selections, identical text between prompt/presentation variants |
| 4 | `run_experiment.py --run-name X [--execute] [--tag T]` | dry run by default; `--execute` calls the model through the ORIGINAL runner; append-only, resumable |
| 5 | `evaluate_groups.py --run-name X --predictions P` | Pearson, Spearman, MAE, RMSE, macro, CIs, all groups and per gender, baselines. No AUC |
| 5b | `compare_runs.py` | paired differences between two runs on the same groups; `--collapse-children` for nested group sizes; `--repeats` for variation across repeated samples |
| analysis | `truncation_audit.py`, `feasibility_reports.py` | where text is cut; label-source and extreme-group feasibility (nothing is built) |
| human | `prepare_human_validation.py`, `human_agreement.py`, `benchmark/human_validation/` | blind annotation packets (not filled) and the agreement analysis |

## Design of the prepared variants
* **Groups are fixed.** 400 users (200 m, 200 f), seed 42. The shuffle that forms groups does not depend on the group size, so groups of 5 are
  nested in groups of 10, which are nested in groups of 20. Group ids are `grp<size>_NNN` (`grp10_001` ... stay identical in every size-10 run).
  Only `--sampling-seed` changes which comments are drawn; `--seed` would also change selection and grouping and must not be used for repetitions.
* **Nested text budgets.** Complete-comment samples for 100 < 200 < 250 < 500 < 1000 words per user are built by extending the previous stage, so
  the comments of a smaller budget are always contained in the larger one. Rule: walk the user's comments in a fixed pseudo-random (or chronological)
  order; take a comment if the running total stays <= budget x 1.10; stop at >= budget; if a user ends below budget x 0.90 (only long comments), continue
  with comments up to 2 x budget (tier 2). A comment is never cut. Budgets outside the chain (50) are built from scratch (nesting is reported).
* **Strict truncation** = the same selection with the end cut to exactly the budget (last comment cut at a word boundary). `truncation_stats.json`
  of every run reports the differences for both rules.
* **Presentation**: `--presentation separated` shows the same comments under anonymous "Person k:" headings (order of people shuffled; own template
  `opus_zero_shot_group_separated_v1.txt`).
* **Prompt**: `--prompt-variant original` renders the exact original single-person prompt with the same group text.
* **Group size**: `--group-size 5 --total-words 1000` controls TOTAL input length (200/100/50 words per user for sizes 5/10/20);
  `--group-size 5` alone keeps 100 words per user (controls INFORMATION PER USER, total text changes).
* **Personality subreddits**: `--include-personality-subreddits` keeps the same users and groups and only allows those subreddits' comments
  (the original leak regex still applies). `text_clues.json` counts comments from those subreddits and comments with personality words; nothing is removed automatically.
* Labels/gender/usernames never enter prompts; the usernames of a group are also filtered out of its comments.

## Privacy
Everything under `data/pandora/` (git-ignored) is private: cache, participants, prompts with raw text, `groups_private.jsonl` (membership), annotation packets.
Reports only use counts.

## Statistical caveats
* 40 groups (20 per gender) detect only large correlations (|r| >= 0.31 overall, >= 0.44 per gender).
* Runs on the same groups are paired: use `compare_runs.py`. Groups of different sizes are not independent (nested): collapse them onto the base groups.
* Group size and word budget change the target distribution (SD of group means about 1/sqrt(size) of the individual SD) and the amount of text,
  so error and correlation values are not comparable across settings without the paired/baseline context.
* No setting is claimed to be optimal before results exist.
