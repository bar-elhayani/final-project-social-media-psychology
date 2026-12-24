# TraitScope · Architecture 1

> **Two parallel A1 source versions are preserved.** This directory is the BGU deployment used by Bar for the current smoke job. Yahli’s newer independent branch snapshot is in [yahli_upstream/](yahli_upstream/README.md). See [version selection and provenance](UPSTREAM_VARIANTS.md). Do not combine those sources or share their output roots.

> **Integrated source:** run from this directory with the pinned environment. See [current release status](RELEASE_STATUS.md) and [the local BGU changes](INTEGRATION_SOURCE.txt). The original provisional instructions below are retained for historical context; use the approved two-file manifest and current BGU scripts, not the old Colab payload.

> **BGU staging copy:** the input adapter has been updated to use the team's approved two-file manifest with the exact shared contract from Bar's commit. Set `A1_MANIFEST` to the existing approved manifest directory, `A1_DIGEST` to the team-approved header hash, and `A1_PRIVATE` to a separate restricted output directory. The provisional five-file input description below is historical and does not apply to this staging copy. Do not use the original ZIP/Colab payload for this integration. The model, prompts, conditions, and evaluation code are unchanged.

Frozen Qwen3-4B, individual continuous Big Five scores. The package is isolated from the team's repository. **Pre-integration build**. No official data or results are included. The current boundary follows the planning document only. Reconcile it with the two files on bar before private execution. Do not create a parallel benchmark.

## Quick start

Use an approved Linux NVIDIA GPU host with Python 3.11 and private, persistent storage. Run from the directory containing run.py. The pinned stack is a candidate pending GPU validation. The CPU tests require only NumPy and SciPy. No CPU model fallback exists.

```bash
umask 077
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
nvidia-smi
bash scripts/gpu.sh hardware
```

Only on an approved GPU allocation, prefetch the public model before exposing private files. Set HF_HOME to a persistent cache first if the node is ephemeral.

```bash
python -c "from common import CFG; from huggingface_hub import snapshot_download; snapshot_download(CFG['model'], revision=CFG['revision'], allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])"
HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python synthetic_gpu.py
```

The preflight exercises all five paths with a fictional author and 20 independent direct generations. Inspect the reported GPU, dependency compatibility, memory, errors and repeat hashes. Do not proceed after an incompatible kernel, repeated truncation or unexpected device placement. No model output from the preflight belongs in a performance table.

## Input integration

Obtain Bar's approved manifest release, expected checksum, audit, split statistics, label directions, shared baseline prompt, evaluator and missing-score policy. Read docs/benchmark_manifest_contract.md and docs/pandora_benchmark_protocol.md at the same commit. Compare preprocessing evidence, schema and evaluation on synthetic predictions. Replace the adapter if these differ. Keep original identifiers and order unchanged. Never reformat shared files just to pass local checks. No approval is implied by this README.

The provisional adapter expects these files under A1_PRIVATE/benchmark.

* manifest.csv with user_id (16 lowercase hex), split (train/validation/test), n_words, n_comments, label_type and text_sha256 (SHA-256 of UTF-8 comments joined by LF without trailing LF).
* texts.jsonl with user_id first and comments as an ordered list of strings. labels.csv with user_id first and O,C,E,A,N. Only requested records are interpreted. File hashing scans bytes for integrity. For strictly sealed releases, use team-provided split readers and signed split digests instead.
* audit.json with version, traits in OCEAN order, N equal to Neuroticism, scale [0,100], both seeds 42, excluded_subreddits 41 and the boolean attestations listed in benchmark.py. These attestations cannot establish filter correctness independently. Verify the named subreddit file and regex against the data lead's report.
* checksums.json maps the four preceding filenames to their SHA-256 digests. A1_DIGEST is the independently confirmed SHA-256 of that mapping serialized by Python json.dumps with sort_keys=True and default separators. These are **provisional** conventions. No checksum is generated from untrusted data for approval.

## Pilot

Set the following values only after review. Use a restricted non-synced directory outside the checkout. Never store secrets in this package.

```bash
export A1_PRIVATE=/approved/private/traits
export A1_DIGEST='<independently verified digest>'
export A1_POLICY=mean   # or paired_complete according to the agreed protocol
export A1_CONTRACT_REVIEWED=yes
bash scripts/gpu.sh check
bash scripts/gpu.sh smoke
```

Review runs/<digest>/smoke/runtime.json and repeat.json under A1_PRIVATE. The first five authors in a Train-only seed-42 permutation form the smoke group. The same first five are included in the 30-author pilot, timed independently. A separate 20-call stability diagnostic uses a single fixed input. Inspect valid, distinct, raw_distinct and stable. The hard quality checks use at least 95% valid rows in each condition and 90% exact quotes across extraction attempts. Check stage token limits and profile semantics manually.

```bash
bash scripts/gpu.sh pilot
# Alternative on the cluster, from this directory with the virtualenv activated
sbatch scripts/job.sbatch pilot
```

Use one writer. Resubmit the identical command after interruption. Successful calls and completed rows are reused within the same run. Finalized failure rows are retained. A changed signature blocks resume. Slurm requests one GPU for eight hours. Adjust queue and time for the site. Review the private pilot_he.md, runtime.json, timing.csv and run.json. Inspect both reviewer sheets locally for residual identifiers before authorized review. Rate each example independently for relevance (yes/no), recording rationale. Do not distribute unreviewed quotations. Fewer than 50 verified examples require further approved Train auditing. No agreement is inferred.

**Stop here.** Present measured cost and runtime to the project owner. The following flags attest to approvals already received and must never be used in anticipation of approval.

## Validation, lock and Test

```bash
for v in v1 E2 P2 D2 Q2; do
  bash scripts/gpu.sh validation --version "$v" --approved || exit 1
done
bash scripts/gpu.sh freeze --approved
# Only once all three team locks have been confirmed
bash scripts/gpu.sh test --approved --team-locked
bash scripts/gpu.sh evaluate --approved --team-locked
bash scripts/gpu.sh report --approved --team-locked
```

Evaluation runs inside each validation/test command. The evaluate command reads the saved result without reopening labels. The report command uses aggregate bins and tables. Keep the entire output private. Compare the frozen hash against the team's registered lock before test. The on-disk lock prevents ordinary repeats within one storage root, not deliberate removal or a second independent copy.

The default sensitivity study contains the reference wording and four one-stage alternatives. Set stage_versions in configs/base.json before starting to 1, 2 or 3 per stage. Add E3, P3, D3 or Q3 to the command loop as appropriate. Candidate prompts differ only in that stage's guidance. Selection uses validation C4 Macro Pearson for E/P/Q, with the earliest simpler option within less than 0.02 of the best eligible score. D is absent from C4. Its separate C3 sensitivity result is descriptive and the direct reference stays fixed. No untested combination is selected. Confirm this choice with the team before the official run.

## Colab

Open scripts/colab.ipynb on an approved free GPU runtime. The notebook embeds a source-only ZIP and checks its digest. Execute setup, then enable FREE_GPU_CONFIRMED only after checking allocation. Stop after the synthetic GPU test until private storage and the contract are approved. Reuse the exact same restricted persistent path and release after disconnects. If Drive is authorized, explicitly enable the mount. Otherwise supply an existing approved persistent POSIX mount. Notebook outputs and runtime files are private. Never assume Colab remains connected. After restart repeat setup and model prefetch, remount and rerun the interrupted phase. Completed phases return immediately. For a frozen run skip smoke and pilot cells and restore environment variables via the storage cell. No data upload is built in.

## Provenance and maintenance

* common.py holds deterministic scoring and strict JSON utilities. scripts/key.py rebuilds the item bank from the [official key](https://ipip.ori.org/newBigFive5broadKey.htm). Run only on a development copy and review item digest changes.
* pipeline.py validates citations, references, output ranges and the ablation schema. experiment.py checkpoints each attempt. gpu.py loads [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) offline.
* benchmark.py is the only input boundary. run.py controls experiment gates. evaluate.py produces metrics and paired effects. figures.py exports private PDF and PNG figures.
* Rebuild with python scripts/package.py from the full source release. Only named code and documentation enter the archive. Do not commit any private data or runtime folders. The Git field can be unversioned in Colab. File hashes are authoritative for this build. Archive pip freeze privately for the accepted GPU environment.
