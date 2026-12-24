# Architecture 2 on the BGU Slurm cluster

Nothing here submits a job by itself. `cluster/run.sh` belongs to another user and is not used.
Replace `USER@HOST` and `GPUTYPE`.

## 1. Transfer (from the Mac, repository root)

Code (the leak regex is read from the one script listed; `data/` is never copied):

    ssh USER@HOST 'umask 077; mkdir -p ~/traitscope/{repo,models,manifest,logs,runs}; chmod 700 ~/traitscope'
    rsync -av --relative --exclude __pycache__ \
      src tests cluster/arch2 benchmark/configs requirements-arch2.txt docs/benchmark_manifest_contract.md \
      scripts/opus_extremes_experiment/build_zero_shot_prompts.py  USER@HOST:traitscope/repo/

Model artifacts (their pinned hashes are verified again every time they are loaded):

    rsync -av ~/.cache/traitscope-arch2/roberta-base ~/.cache/traitscope-arch2/roberta-base-encoder \
      USER@HOST:traitscope/models/

Approved manifest (participant data; Bar confirmed on 21 December 2026 that the authorization covers the
cluster). Never through git.
The pseudonym salt and the raw CSV files stay on the Mac.

    rsync -av --chmod=D700,F600 ~/traitscope-private/manifest/approved USER@HOST:traitscope/manifest/
    # macOS rsync without --chmod: copy with -av, then: ssh USER@HOST 'chmod -R go-rwx ~/traitscope'

## 2. Environment (once)

Run the installation in a Slurm CPU job, not on the login node: the package downloads and the PyTorch
installation are heavy. Put the commands below in a small batch script and submit it with `sbatch`.

    module load anaconda
    conda create -y -n traitscope python=3.13
    source activate traitscope
    pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
    pip install -r ~/traitscope/repo/requirements-arch2.txt
    cp ~/traitscope/repo/cluster/arch2/arch2.env.example ~/traitscope/arch2.env
    chmod 600 ~/traitscope/arch2.env      # then set ARCH2_MANIFEST_HASH

The job scripts set `USE_HUB_KERNELS=NO` (in `common.sh`). Without it the first feasibility job (25791281)
failed offline, because Transformers 5.27.1 tried to load a kernel from the Hugging Face Hub that was not cached.
Set it yourself if you run the code outside these scripts.

## 3. Feasibility job (synthetic data, about an hour at most)

    cd ~/traitscope/repo
    sinfo -o "%P %G %D"                   # the GPU type names
    sbatch --gpus=GPUTYPE:1 --output=$HOME/traitscope/logs/%x-%j.out cluster/arch2/feasibility.sbatch

The job tests users of 3, 4, 6 and 8 chunks. Read the log: GPU and driver, "GPU arithmetic ok", the test result (on a CUDA node only the MPS tests are
skipped: 8), and the recommended physical batch per variant. Reports: `~/traitscope/runs/feasibility/`.
Use fp32 if the recommended batch is at least 1. Change `ARCH2_PRECISION` to fp16 only if needed,
and then for all three variants.

## 4. Training (submit from the repository root; the three jobs may run in parallel)

    for MODE in frozen partial lora; do
      sbatch --gpus=GPUTYPE:1 --job-name=ts-$MODE --output=$HOME/traitscope/logs/%x-%j.out \
        --export=ALL,ARCH2_PHYSICAL_BATCH=4 cluster/arch2/train.sbatch $MODE
    done

Use the recommended batch for each variant; the effective batch stays 16 users. A preempted or timed-out
job is requeued or resubmitted with the same command and resumes. Keep the same GPU type and settings:
resume is refused when they differ.

## 5. After model selection is finished (validation only until here)

    sbatch --gpus=GPUTYPE:1 --output=$HOME/traitscope/logs/%x-%j.out \
      cluster/arch2/evaluate_test.sbatch $HOME/traitscope/runs/<run-dir>
    python -m src.finetune.cli compare $HOME/traitscope/runs/*_seed42_*

Results of the real experiment (nine validation runs and the single test evaluation) are summarized in
`docs/architecture2_results.md`; the job numbers are in `benchmark/experiments/architecture2/slurm_jobs.json`.
The feasibility job that passed was 25791508 (292 tests, 284 passed, 8 MPS skips, RTX 4090).

Copy back only `summary.json`, `test_summary.json` and logs. `best.pt`, `last.pt` and
`test_predictions.jsonl` are participant-derived: keep them outside git.
