# Architecture 3 runbook — PREPARE, then authorized execution only

## Current repository / benchmark

Target: `bar-elhayani/final-project-social-media-psychology`, branch `menashko`.
Reviewed `menashko` / `main` at `e2a5868444516309a0ddbc4a1ae1bb20f4fdbd7e` and
`bar` at `2c53863f0e5861eadbd3080bcc96a17ebebf889f`. The latter has the authoritative
[approved PANDORA protocol](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/2c53863f0e5861eadbd3080bcc96a17ebebf889f/docs/pandora_benchmark_protocol.md)
and [manifest contract](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/2c53863f0e5861eadbd3080bcc96a17ebebf889f/docs/benchmark_manifest_contract.md).
The shared contract and split validator in `src/benchmark/` are exact copies of that commit.
No other architecture code or existing experiment outputs are copied or modified.

Approved manifest SHA-256 (reported by the team, not independently verified against private bytes):
`2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962`.
The team reports 1,143 users, 800 train / 172 validation / 171 test. The protocol is approved,
uses the original 0–100 OCEAN labels with mixed questionnaires and raw/percentile scores, and
does not collapse whitespace. Keep all original segments, IDs and split assignments unchanged.
The original manifest files are `manifest.json` and `users.jsonl` and live outside git.
For deployment on Bar's existing BGU account, use the dedicated
[Bar cluster runbook](architecture3_bar_cluster.md) and `cluster/probing/bar.env.example`.
The original source remains at the documented `~/traitscope/manifest/approved`;
the A3 projection and results live in a separate private root. The steward may
explicitly approve that exact absolute external source without copying it.
The team reports authorization for PANDORA on the BGU cluster. The required Reddit removal/account
deletion check remains an open data-governance item in the team's protocol: agree with the supervisor
before processing. Never transfer participant data to a public repo, external LLM, or unapproved cloud.

## 1. Software-only preflight

```sh
python -m pip install -r requirements-probing.txt
python -m pytest -q tests/probing
python -m src.probing prepare --software-tests --state readiness.json
python -m src.probing.slurm
```

The Slurm command prints a plan, not a submission. Running real commands without the exact
authorization and approval record must fail closed. The tests create temporary synthetic fixtures
only; they are not experimental outputs. No GPU model, real corpus, or private manifest is used.

## 2. External prerequisites (PREPARE stops here)

- On the BGU cluster, obtain an authorized copy of the **existing approved manifest** from its steward.
  Do not download/rebuild PANDORA or make a new split just for A3. If the official manifest cannot
  be supplied, use the team's existing builder (`src/benchmark/pandora.py` on `bar`) and approved
  config, with separate team review and sign-off; the A3 candidate builder is fallback only.
- Confirm the supervisor's data-governance decision, data authorization, an isolated private
  compute/storage root outside git, and the GPU account/partition/type. Verify via `sinfo` and
  `nvidia-smi` on an allocated node. Do not use the CPU login node for heavy jobs.
- Confirm the Qwen3-4B model and tokenizer revision already configured in the extraction YAML,
  aligned with [Architecture 1's config](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/6082e68211fd9c2264be98dcc8fca72a21b5c827/architecture_1/configs/base.json):
  `1cfa9a7208912126459214e8b04321603b3df60c`. The pin is documented but the actual snapshot is not
  verified. Retain the immutable revision in a private config and pre-cache it. Install the appropriate CUDA PyTorch build
  and `requirements-probing-gpu.txt` on approved infrastructure; check NF4/FP16 support.
- Obtain compatible GTE predictions/embeddings and comparison approval from the team. No
  common standalone evaluator was found; the A3 reference evaluator and A2 metrics must be
  reconciled before final combined reporting. The A2 reports use un-clipped predictions;
  A3's prespecified 0–100 clipping must be reported explicitly and agreed for fair comparison.
- Copy the approval template outside git, fill actual steward / operator approval details
  (never self-approve), approved root, canonical hash, and config digests printed by:
```sh
python -m src.probing config-hashes --config "$TS_CONFIG"
```
  All real operations require the exact user command `RUN REAL EXPERIMENTS`.
  The configuration refuses unresolved revisions; the A1 pin is pre-filled, but actual config
  approval, availability and GPU verification are still required.

## 3. Authorized steward: project the official manifest into sealed split files

The combined official JSONL includes held-out inputs and labels. The following command is a
separately authorized **data-steward operation**, not a modeling step. It invokes the shared
contract validator, checks the canonical approved hash, preserves IDs, comments, whitespace,
labels, and order exactly, then writes split-sharded files with a derived SHA-256 seal.
Missing instrument family, label type and pilot information are explicitly marked unknown,
not guessed. It also audits word budget and normalized exact comment duplicates.
No test data is read by the subsequent train/validation modeling loader.

After the real-run command and steward authorization, set:

```sh
export TS_AUTHORIZATION='RUN REAL EXPERIMENTS'
export TS_PRIVATE="$HOME/traitscope-private"
export TS_APPROVAL="$TS_PRIVATE/approval.json"
export TS_CONFIG="$TS_PRIVATE/extract.yaml"
export TS_MANIFEST="$TS_PRIVATE/arch3-projection"
# Official manifest directory is provided by the authorized steward.
python -m src.probing partition-team-manifest --authorize "$TS_AUTHORIZATION" \
  --private-root "$TS_PRIVATE" --approval "$TS_APPROVAL" \
  --source "$TS_PRIVATE/manifest/approved" --manifest "$TS_MANIFEST"
```

The steward verifies the derived hash and records it in `frozen_manifest_sha256` in the
approval JSON; retain the original `canonical_manifest_sha256` as well.
Keep the test subdirectory inaccessible to model developers where feasible. The source original
and projection are private participant data. Do not add them to GitHub.

## 4. Train and validation run

With the approved derived seal, approved resolved extract/probe hashes and GPU available:

```sh
python -m src.probing manifest-check --authorize "$TS_AUTHORIZATION" \
  --private-root "$TS_PRIVATE" --approval "$TS_APPROVAL" --manifest "$TS_MANIFEST"
bash cluster/probing/launch.sh run
```

A single run checks ten real train authors (shape, token coverage, repeatability, runtime/VRAM),
extracts all six hidden states in one frozen Qwen forward per chunk, caches train/validation only,
fits Ridge, selects alphas/layers, reports validation metrics and intervals, runs joint shuffle and
approved random control, optionally runs the approved precision diagnostic when `TS_PRECISION_DIAGNOSTIC=1`, and emits a selection lock.
It cannot access held-out data. If control approval or GTE input is absent, the respective stage is
reported pending. Use the same resolved config and private store for resume. Separate commands:

```sh
bash cluster/probing/launch.sh smoke
bash cluster/probing/launch.sh extract --split train
bash cluster/probing/launch.sh extract --split validation
bash cluster/probing/launch.sh verify-features
bash cluster/probing/launch.sh fit
bash cluster/probing/launch.sh controls
bash cluster/probing/launch.sh precision --precision-n 50 --alternate-precision fp16
bash cluster/probing/launch.sh lock
```

Random initialized Qwen requires resource approval, FP16/FP32 and enough VRAM; only if team-approved,
use `TS_RANDOM_CONTROL=gaussian` as a weaker proxy, never an equivalent random-weight architecture.
For GTE, provide approved `TS_GTE_PREDICTIONS` with a provenance sidecar (canonical or projection manifest
hash, split, GTE method, model revision). The optional train/validation feature adapter accepts aligned
GTE features tied to the canonical benchmark hash. The original key namespace must match exactly.
For precision, NF4 vs alternate FP16/FP32 is train-only. If limited resources, document the limitation.

### Slurm

```sh
export TS_PARTITION=YOUR_APPROVED_PARTITION
# TS_ACCOUNT is optional when the cluster provides a default account (as Bar's did).
export TS_GRES=gpu:1 TS_SHARDS=1 TS_MAX_PARALLEL=1 TS_MEM=32G TS_JOB_TIME=08:00:00
python -m src.probing.slurm                # dry plan
# Only when real execution has been authorized:
python -m src.probing.slurm --submit
```

Actual partition, GPU type, time, memory, and shard count depend on measured smoke resources.
Validate scripts with `bash -n` and package versions on cluster. The scheduler submits one
fast job that runs the authorized real smoke first, then train extraction, validation extraction,
and fit/controls in sequence. Its four-hour target is not an artificial timeout; request sufficient
cluster-approved wall time and resume from checkpoints if necessary. Store logs and outputs privately. Define either `TS_GPU_TYPE`
or `TS_GRES` (not both). All Qwen model/tokenizer revisions must be pre-cached; job loading is offline.
The team's Architecture 2 runbook confirms RTX 4090 was used there, not guaranteed for A3.

## 5. Held-out test (separate lock and approval)

A team-approved JSON matching the **projection** hash and exact selection-lock file hash must certify
all team locks and explicit held-out evaluation authorization. The approved canonical source hash
also appears in the A3 lock for shared comparisons. Candidate data cannot enter the test stage.

```sh
bash cluster/probing/launch.sh heldout --team-approval "$TS_PRIVATE/team-test-approval.json"
```

No tuning/refitting on held-out users. Exactly one authorized evaluation; interrupted state requires
operator review. Compare locked intermediate/final models using paired user-level statistics.
Only safe, explicitly approved aggregate results and hashes may be published.

## 6. Readiness limitations

PREPARE implements and tests software using fixtures; neither the private manifest nor the
GPU/weights were downloaded or executed. Actual pinned artifact availability, CUDA compatibility, real smoke
measurements, canonical GTE predictions and shared evaluator integration remain unverified.
The canonical protocol and benchmark counts are team-reported, not new A3 experimental results.
Real execution is blocked until authorization, actual private input, resolved config and compute access.
No experiments or Slurm jobs are triggered by committing code.
