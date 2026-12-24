# TraitScope - Architecture 3: how to run on Bar's BGU cluster

> **Historical runbook or PREPARE snapshot.** See [current integration status](RELEASE_STATUS.md) for the latest experiment/release status; the original instructions and PREPARE statements below are preserved for provenance. In the integrated repository, run from the architecture directory or deploy its contents to the approved independent cluster location.

**Current status: PREPARE only. No real experiment has been run.**

Run these instructions on the `menashko` branch, using Bar's authorized BGU
cluster access. Steps are in order. Do not execute the RUN or TEST sections until
the corresponding explicit user and team/data-steward approvals are in place.
Never share credentials, copy participant data to GitHub, or modify the A2 runs.

## 0. What will run

| Item | Configuration |
|---|---|
| Input | The existing approved PANDORA manifest, exactly as in A2 |
| Source on Bar's cluster | `$HOME/traitscope/manifest/approved/{manifest.json,users.jsonl}` |
| Users | 800 train, 172 validation, 171 held-out test |
| Model | Frozen `Qwen/Qwen3-4B`, NF4, FP16 compute |
| Model/tokenizer revision | `1cfa9a7208912126459214e8b04321603b3df60c` (A1 configured pin) |
| A3 code | `$HOME/traitscope-a3/repo` |
| A3 private settings, cache and results | `$HOME/traitscope-a3-private` |
| Slurm | `main`, one GPU by default, four CPUs, 32 GB RAM |

The source remains untouched. The separately authorized steward creates a
sealed split projection for A3. There is no new sampling or train/test split.
The performance target is approximately **2-4 hours** on a 4090-class GPU
and four CPU threads, not a measured guarantee. Model preparation and queue
time are additional. The allocation requests eight hours of headroom so it
can finish if the four-hour target is missed; there is no artificial four-hour
timeout. Test is submitted separately only after locks.

The faster path keeps all 1,143 authors and all 100 shuffle iterations:
independent chunks from up to eight authors share a GPU batch (up to eight
chunks per forward), and a train-only Ridge factorization per layer is reused
for the shuffle null. The real smoke checks the cross-author batching against
individual inference and measures actual speed/VRAM. Optional precision
diagnostics are not requested by default. Do not downsample the shared cohort
or substitute a cheaper control without a new, explicitly approved protocol.

## 1. Deploy code (on Bar's computer, not the cluster login node)

Use the same SSH target used for A2. Replace `BAR_USER@BAR_HOST` with that
existing BGU SSH login; no new personal account is required. Run in a new local
directory. If an A3 checkout already exists, update it to `menashko` rather than
clone over it.

```bash
export BGU_SSH='BAR_USER@BAR_HOST'
git clone --branch menashko --single-branch \
  https://github.com/bar-elhayani/final-project-social-media-psychology.git traitscope-a3-code
cd traitscope-a3-code
git rev-parse HEAD
ssh "$BGU_SSH" 'umask 077; mkdir -p ~/traitscope-a3/repo ~/traitscope-a3-private/hf-cache/hub; chmod 700 ~/traitscope-a3-private'
git archive HEAD README.md README.architecture3.md src tests/probing cluster/probing \
  configs/probing docs requirements-probing.txt requirements-probing-gpu.txt pytest.ini \
  | ssh "$BGU_SSH" 'umask 077; tar -xf - -C ~/traitscope-a3/repo'
git rev-parse HEAD | ssh "$BGU_SSH" 'umask 077; cat > ~/traitscope-a3-private/source-commit.txt'
```

This transfers tracked code/docs only, not PANDORA, model artifacts or old A2
results. Bar used the same SSH/code-transfer approach for A2. When deploying a
later code revision after experiments have begun, use a separate code/run root;
do not overwrite the code of an active or locked run.

## 2. Set up the cluster paths (on Bar's cluster)

```bash
ssh "$BGU_SSH"  # from the local machine; skip if already connected
umask 077
cd "$HOME/traitscope-a3/repo"
cp -n cluster/probing/bar.env.example "$HOME/traitscope-a3-private/arch3.env"
chmod 600 "$HOME/traitscope-a3-private/arch3.env"
source "$HOME/traitscope-a3-private/arch3.env"
unset TS_AUTHORIZATION

# File presence only; do NOT print or read participant records.
test -r "$TS_BAR_MANIFEST_DIR/manifest.json" && \
test -r "$TS_BAR_MANIFEST_DIR/users.jsonl" && echo 'Approved source files present'
sinfo -o '%P %G %D'
```

If either file is absent or inaccessible, STOP and ask the data steward for the
actual approved directory. Do not search other accounts or download a new
dataset. If the location differs from A2, set `TS_BAR_MANIFEST_DIR` to the
actual authorized directory in the private `arch3.env`.

Edit the private `arch3.env` if a specific GPU type is required: set
`TS_GPU_TYPE` to the exact name returned by `sinfo` (RTX 4090 was A2 hardware,
not a confirmed current allocation). Leave `TS_ACCOUNT` blank if the BGU
default account works, as in A2. Keep `TS_SHARDS=1` and `TS_MAX_PARALLEL=1`
for the first run. Never set GPU type and `TS_GRES` simultaneously.
`TS_JOB_TIME=08:00:00` is the requested scheduler wall time, not the expected
runtime. Leave enough cluster-approved headroom rather than imposing a stop at
four hours.

## 3. Install the environment once (authorized CPU allocation)

Use the CPU partition Bar used for A2; its actual name is site-specific, so
choose it from `sinfo`. Software installation is separate from experiments.
Do not run large installation or GPU work on the login node. Example from
the cluster session (replace `YOUR_CPU_PARTITION`):

```bash
export CPU_PARTITION='YOUR_CPU_PARTITION'
srun --partition="$CPU_PARTITION" --time=02:00:00 --cpus-per-task=4 --mem=16G --pty bash
cd "$HOME/traitscope-a3/repo"
source "$HOME/traitscope-a3-private/arch3.env"
module load anaconda
conda create -n traitscope-a3 python=3.11 -y
source activate traitscope-a3

# A2's documented CUDA 12.6 PyTorch build; confirm compatible wheel/driver.
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-probing.txt -r requirements-probing-gpu.txt
python -m pip check
exit
```

If the environment already exists, activate and verify it instead of recreating
it. If the documented PyTorch build is unavailable for the selected Python or
driver, STOP and use Bar's verified, compatible CUDA build with the team's
approval. Do not install a CPU-only Torch for the GPU pipeline. If compute
nodes lack package internet access, stage an approved wheelhouse on the
network-enabled machine and install from it. The A3 Python/GPU stack has not
yet been proven on the cluster; keep the A2 environment unchanged.

## 4. Run PREPARE checks (no real experiments)

Back in the cluster session:

```bash
cd "$HOME/traitscope-a3/repo"
source "$HOME/traitscope-a3-private/arch3.env"
unset TS_AUTHORIZATION
source "$TS_ENV_SETUP"
cp -n configs/probing/extract_qwen4b.yaml "$TS_CONFIG"
cp -n configs/probing/approval.template.json "$TS_APPROVAL"
chmod 600 "$TS_CONFIG" "$TS_APPROVAL"

for f in cluster/probing/*.sh cluster/probing/*.sbatch cluster/probing/bar.env.example; do
  bash -n "$f" || exit 1
done
python -m pytest -q tests/probing
python -m src.probing config-hashes --config "$TS_CONFIG" --probe-config "$TS_PROBE_CONFIG"
bash cluster/probing/submit.sh --dry-run
```

Expected: 45 software tests pass (synthetic/mocked only), and the dry-run
prints one `fast_run.sbatch` job without job IDs. Recheck
after any code change. Local Windows tests passed; Linux shell syntax and
the live BGU environment still need these checks. **Stop here in PREPARE.**
Leave `TS_AUTHORIZATION` unset. Neither the source data nor Qwen are opened.

## 5. Stage the pinned model and record real approvals (only when authorized)

Do this model-only transfer from an approved, network-enabled computer once
the team has authorized model resource staging and confirmed the A1 pin.
Do not send any PANDORA content to Hugging Face. If a verified cache for this
exact revision already exists, reuse the approved cache instead of downloading.

```bash
# On the approved network-enabled computer, with BGU_SSH defined as in step 1.
python3 -m venv "$HOME/traitscope-a3-download-env"
source "$HOME/traitscope-a3-download-env/bin/activate"
python -m pip install huggingface_hub
export HF_HOME="$HOME/traitscope-a3-model-cache"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_HUB_CACHE
python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")'
rsync -av "$HF_HOME/hub/" "$BGU_SSH:traitscope-a3-private/hf-cache/hub/"
deactivate
```

The cache preserves blobs and snapshot symlinks. On the cluster, the job
loader enforces offline loading of the exact model/tokenizer revision. If the
pin or cache is missing, investigate; do not silently substitute another model.

On the cluster (after sourcing `arch3.env` and `TS_ENV_SETUP`), obtain exact
absolute paths and resolved config digests:

```bash
realpath "$TS_PRIVATE"
realpath "$TS_BAR_MANIFEST_DIR"
python -m src.probing config-hashes --config "$TS_CONFIG" --probe-config "$TS_PROBE_CONFIG"
nano "$TS_APPROVAL"
```

The data steward/operator must populate the private approval JSON with
recorded, actual authorization. Do not invent an approver or turn flags on
just to bypass checks. Keep the canonical hash from the template:
`2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962`.

| Approval field | Required value when actually approved |
|---|---|
| `private_processing_approved` | `true` only after private BGU processing approval |
| `approved_by`, `approval_reference` | Real approver and documented approval reference |
| `private_root` | Exact output of `realpath "$TS_PRIVATE"` |
| `canonical_manifest_source` | Exact output of `realpath "$TS_BAR_MANIFEST_DIR"` |
| `canonical_manifest_reference` | Real approved manifest/protocol reference |
| `manifest_steward_partition_authorized` | `true` only after steward authorization |
| `extract_config_sha256`, `probe_config_sha256` | Exact printed resolved config digests |
| `frozen_manifest_sha256` | Leave `null` until step 6 produces and the steward approves the projection hash |
| `random_weights_approved` | `true` only when the team approves the random-weight Qwen control (required for normal complete A3) |
| `precision_diagnostic_approved` | `true` only when the precision diagnostic is approved |

Resolve the shared protocol's open PANDORA removal-check/data-governance
decision with the supervisor first. Keep candidate-build and Gaussian proxy
flags off unless separately approved. Do not fake GTE results: the shared
baseline must come with matching canonical provenance, or it is reported pending.

## 6. RUN: prepare the sealed projection and submit jobs (explicit authorization)

**Do NOT run the following block until Roy explicitly authorizes the real
experiments, the team/steward approvals are recorded, the model is cached and
the checks in steps 1-5 pass.** Use Bar's authorized account. All work remains
on the BGU cluster. The combined source contains held-out material, so this
projection is a separately authorized steward operation; the later modeling
workers read only the train/validation split payloads.

```bash
cd "$HOME/traitscope-a3/repo"
source "$HOME/traitscope-a3-private/arch3.env"
source "$TS_ENV_SETUP"
export TS_AUTHORIZATION='RUN REAL EXPERIMENTS'
bash cluster/probing/launch.sh partition-team-manifest --source "$TS_BAR_MANIFEST_DIR"
```

The command verifies the original canonical hash and prints the derived
projection hash. If a verified projection already exists, do not repartition
or overwrite it. The steward must review its provenance and record the
approved value in `frozen_manifest_sha256` inside `$TS_APPROVAL`:

```bash
nano "$TS_APPROVAL"  # steward: record the actual approved derived hash
bash cluster/probing/launch.sh submission-check
bash cluster/probing/submit.sh --dry-run
```

Check the approved split counts (800 train, 172 validation), canonical hash,
resolved configs, GPU type/partition, memory and time limits. If an approved,
aligned GTE validation prediction file is available, set
`TS_GTE_PREDICTIONS` to that private file with its matching `.run.json`
sidecar. If the team approved the precision diagnostic, set
`TS_PRECISION_DIAGNOSTIC=1`. Otherwise leave these variables unset. Use the
approved random-weight control; do not substitute Gaussian silently.

Only after confirming all of the above:

```bash
bash cluster/probing/submit.sh --submit
squeue -u "$USER"
```

The scheduler prints one job ID and runs these stages in one GPU allocation:

1. **Smoke:** ten real training authors; checks repeatability, shape, coverage,
   runtime and VRAM.
2. **Train extraction:** one Qwen forward per chunk, six layers at once.
3. **Validation extraction:** same procedure, only after train succeeds.
4. **Fit/controls:** Ridge grid, selection, shuffle, approved random control,
   optional precision diagnostic and selection lock.

Each stage begins only after its predecessor succeeds. A single allocation
avoids repeated model loads/queue gaps for train and validation. The held-out
test is not in the job. If a scientific or infrastructure error occurs, inspect
the logs; if Slurm preempts or times out, resume the same approved configuration
from checkpoints when permitted. The code has no four-hour early-stop rule.
Do not submit duplicate jobs. Feature files and shuffle checkpoints allow resumption.

## 7. Monitor jobs and inspect results privately

```bash
squeue -u "$USER"
ls -lt "$TS_PRIVATE/logs"
sacct -j YOUR_JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
find "$TS_PRIVATE/runs" -name real_smoke.json -o -name validation_report.json -o -name selection_lock.json
```

Use the actual job IDs printed by the scheduler. Results are in
`$TS_PRIVATE/runs/<run_id>/`; features are in `$TS_PRIVATE/features/`. Look at
`real_smoke.json` for measured `batched_mean_seconds` per author and peak GPU memory; the
validation report contains aggregate metrics. `A3-CS.json` is the shuffle
control; `A3-CR.json` the approved random control; `selection_lock.json` is
the frozen validation-only selection. Read run files only in approved private
storage. Do not upload individual predictions, identities, text or labels.

## 8. HELD-OUT TEST: separate team authorization only

Do not run until all team locks are verified, the required controls completed,
and the team explicitly authorizes the final held-out evaluation. Use the
exact selection lock from the current completed run, not an arbitrary older
file. Create the private team approval file from the template:

```bash
cp -n configs/probing/team-test-approval.template.json "$TS_PRIVATE/team-test-approval.json"
chmod 600 "$TS_PRIVATE/team-test-approval.json"
find "$TS_PRIVATE/runs" -name selection_lock.json
# Replace CURRENT_RUN_ID with the verified run ID, then calculate its lock hash.
sha256sum "$TS_PRIVATE/runs/CURRENT_RUN_ID/selection_lock.json"
nano "$TS_PRIVATE/team-test-approval.json"
```

The real team approval must bind the actual frozen manifest fingerprint and
the printed selection-lock SHA-256, name the real approver/reference, and attest
`all_team_locks_verified` and `heldout_evaluation_authorized` only when true.
The exact authorized configuration and code must be unchanged. Do not reuse
validation GTE predictions for test: unset `TS_GTE_PREDICTIONS` unless a
separately approved, locked test GTE file and sidecar are available.

Then, after separate test authorization, in the approved cluster session
with the real `TS_AUTHORIZATION` and same A3 settings still in effect:

```bash
cd "$TS_REPO"
GPU_ARGS=(--gpus=1)
if [[ -n "${TS_GPU_TYPE:-}" ]]; then GPU_ARGS=(--gpus="${TS_GPU_TYPE}:1"); fi
if [[ -n "${TS_GRES:-}" ]]; then GPU_ARGS=(--gres="$TS_GRES"); fi
ACCOUNT_ARGS=()
if [[ -n "${TS_ACCOUNT:-}" ]]; then ACCOUNT_ARGS=(--account="$TS_ACCOUNT"); fi
srun --partition="$TS_PARTITION" "${GPU_ARGS[@]}" "${ACCOUNT_ARGS[@]}" \
  --cpus-per-task="$TS_CPU_THREADS" --mem="$TS_MEM" --time=02:00:00 \
  --output="$TS_PRIVATE/logs/heldout-%j.out" \
  bash cluster/probing/launch.sh heldout --team-approval "$TS_PRIVATE/team-test-approval.json"
```

This evaluates once using the locked selection, with no re-tuning. If the test
is interrupted, the started marker intentionally blocks a second attempt;
consult the team before any operator recovery. The only outputs eligible for
publication are reviewed, explicitly authorized aggregate results.

## More detail

- [Private cluster setup and runtime assumptions](docs/architecture3_bar_cluster.md)
- [Full experiment runbook and individual commands](docs/architecture3_runbook.md)
- [Scientific protocol and data/approval gates](docs/architecture3_probing.md)
- [PREPARE status (no scientific results yet)](docs/architecture3_prepare_status.json)
- [A3 results status](docs/architecture3_results.md)
- [Bar's original A2 cluster instructions](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/bar/cluster/arch2/README.md)
