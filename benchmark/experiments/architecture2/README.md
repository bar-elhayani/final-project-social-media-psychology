# Architecture 2: aggregate experiment results

Everything here is aggregate. No comment text, manifest record, participant-level prediction, target, user
identifier, pseudonym salt, checkpoint or credential is stored. Narrative and interpretation:
`docs/architecture2_results.md`.

| File | Content |
|---|---|
| `validation_results.json` | nine validation runs: per-run metrics, per-variant mean and sample SD, efficiency, provenance, job table |
| `validation_results.csv` | the same as one table (run, mean and sd rows) |
| `test_summary.json` | the recorded aggregate test summary of the single test evaluation (F1 seed 42, best epoch 3) |
| `statistical_results.json` | reproduction check, point estimates, bootstrap intervals, permutation tests; the recorded test summary is verified against the recomputed metrics (tolerances 1e-6 for correlations, 1e-5 for score-scale metrics) |
| `slurm_jobs.json` | Slurm job numbers, including the failed first feasibility job and the resumed F1 seed 44 run |
| `code_sha256_0aec967.txt` | SHA-256 of every tracked file that was copied to the cluster, taken from commit 0aec967 |

## What was run
Nine validation runs (F0 frozen, F1 last two blocks, F2 LoRA; seeds 42, 43, 44) on the approved manifest
`2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962`, one test evaluation of the prespecified
checkpoint (F1 seed 42, best epoch 3, 171 users, job 25793660), then the statistical analysis. The test
evaluation was not repeated and no model was changed afterwards.

## Provenance of the code
Each run summary records `git_commit: "unknown"`: the cluster copy was transferred as a `git archive` and has
no git metadata. The summaries are unchanged. Commit `0aec967ab02270bc8b12bc20437d5eeba2b51541` is recorded in
`validation_results.json` as the source of the transferred code **based on the recorded transfer procedure**;
it was not verified at run time. To check that the cluster copy is byte-identical to that commit:

    # on the cluster, from the repository copy; 62 small files, run it inside a CPU job
    cd ~/traitscope/repo
    srun --partition=CPUPARTITION --time=00:05:00 sha256sum -c --quiet \
        /path/to/code_sha256_0aec967.txt && echo MATCH

An empty output apart from `MATCH` means every listed file is identical.

**Result of this check:** Slurm job 25794643, 22 December 2026, node ise-cpu128-11, state COMPLETED, exit code
0:0, output `MATCH: all 62 files`, compared against commit `0aec967ab02270bc8b12bc20437d5eeba2b51541`. The cluster
code files therefore matched the source commit at the time of the verification. The training runs themselves
recorded `git_commit: unknown`; this check does not change that. The job is listed in `slurm_jobs.json` and in
the provenance block of `validation_results.json`. This shows that the code present at
the time of the check matches the commit; it cannot prove what ran earlier if files were changed in between.
To regenerate the list locally: `git show 0aec967:PATH | sha256sum` for each path of
`git ls-tree -r --name-only 0aec967 -- src tests cluster/arch2 benchmark/configs requirements-arch2.txt docs/benchmark_manifest_contract.md scripts/opus_extremes_experiment/build_zero_shot_prompts.py`.

## Software verification
Final independent run on the Mac with the real pinned RoBERTa artifacts: 329 tests discovered, 316 passed,
13 hardware skips, 0 failures.

## Reproduction
Needs the private files (not in git): run directories with `summary.json` and `sessions.jsonl`, the approved
manifest, `test_summary.json` and `test_predictions.jsonl`. With the Python of the project environment:

    python -m src.finetune.validation_comparison --runs-dir PRIVATE/results/validation \
        --manifest-hash 2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962 \
        --output-dir benchmark/experiments/architecture2 \
        --source-commit 0aec967ab02270bc8b12bc20437d5eeba2b51541 \
        --jobs-file benchmark/experiments/architecture2/slurm_jobs.json
    python -m src.finetune.heldout_analysis --manifest-dir PRIVATE/manifest/approved \
        --manifest-hash 2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962 \
        --predictions PRIVATE/results/test/test_predictions.jsonl \
        --test-summary PRIVATE/results/test/test_summary.json \
        --output benchmark/experiments/architecture2/statistical_results.json

The outputs in this folder were produced with Python 3.10.12 and NumPy 2.2.6. Bootstrap seed 20261222 and
permutation seed 20261223; with a different NumPy major version the random draws can differ slightly.
