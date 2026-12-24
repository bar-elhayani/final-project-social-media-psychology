# Architecture 3 on Bar's BGU Slurm account (PREPARE)

**No experiment is authorized by this document.** Do not submit jobs, load real
participant text, or download model weights as part of PREPARE. The operator
must explicitly authorize the real run (`RUN REAL EXPERIMENTS`) and the data
steward must supply the actual approval record. Held-out evaluation has a
separate authorization and lock.

## Reuse the existing approved source, not a new dataset

This integration follows Bar's working
[A2 transfer and cluster instructions](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/2c53863f0e5861eadbd3080bcc96a17ebebf889f/cluster/arch2/README.md),
[private environment](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/2c53863f0e5861eadbd3080bcc96a17ebebf889f/cluster/arch2/arch2.env.example),
and [training job](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/2c53863f0e5861eadbd3080bcc96a17ebebf889f/cluster/arch2/train.sbatch).
Bar transferred the approved manifest from his Mac to `~/traitscope/manifest/approved`
with SSH/rsync, and his jobs loaded it with the approved canonical hash. The
team reports 800 train / 172 validation / 171 test authors and the canonical
SHA-256 `2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962`.
The reported source path is not yet verified on the live cluster.

| Purpose | Bar's account path |
|---|---|
| Existing A2 canonical source (read only) | `~/traitscope/manifest/approved/manifest.json` and `users.jsonl` |
| Existing A2 code, models, runs, logs | `~/traitscope/` (unchanged) |
| A3 code only | `~/traitscope-a3/repo/` |
| A3 private output/cache/config | `~/traitscope-a3-private/` |
| A3 split projection | `~/traitscope-a3-private/manifest/projection/` |

The A3 adapter accepts the **exact absolute external canonical source** only
when this path is explicitly recorded in the steward's approval JSON. It
validates the canonical hash and shared contract, preserves comments, IDs,
labels and split assignments, and creates a private split projection. It
does not overwrite, re-filter, re-sample or re-split the original. Training
and validation workers cannot open held-out payloads. There is no need to
copy PANDORA to Roy's PC, rebuild the dataset, or make the source public.

## Cluster setup (code and settings only)

Bar, or an authorized cluster operator, performs the SSH transfer in the same
way as A2. Do not share a personal account/password; use the university's
authorized access procedure. Copy only the committed A3 code into the separate
directory, never participant data from the GitHub repository. Example from a
checked-out `menashko` branch on an approved computer:

```sh
ssh USER@HOST 'umask 077; mkdir -p ~/traitscope-a3/repo ~/traitscope-a3-private; chmod 700 ~/traitscope-a3-private'
rsync -av --relative --exclude __pycache__ \
  src tests/probing cluster/probing configs/probing requirements-probing.txt \
  requirements-probing-gpu.txt pytest.ini README.architecture3.md docs/architecture3*.md \
  USER@HOST:traitscope-a3/repo/
```

Bar's actual A2 provenance also documents a `git archive` transfer. Either
method is acceptable for code; record the verified A3 source commit and code
hash. In Bar's cluster session:

```sh
umask 077
cd "$HOME/traitscope-a3/repo"
cp -n cluster/probing/bar.env.example "$HOME/traitscope-a3-private/arch3.env"
chmod 600 "$HOME/traitscope-a3-private/arch3.env"
source "$HOME/traitscope-a3-private/arch3.env"
# Presence/readability only; no opening or printing manifest contents.
test -r "$TS_BAR_MANIFEST_DIR/manifest.json" && test -r "$TS_BAR_MANIFEST_DIR/users.jsonl" && echo 'Canonical source present'
sinfo -o '%P %G %D'
```

Use partition `main` (as A2), and set `TS_GPU_TYPE` to the exact GPU type
reported by `sinfo` if reserving a particular GPU (RTX 4090 is the documented
A2 hardware, not a guaranteed A3 allocation). Bar's scripts used the default
Slurm account. Set `TS_ACCOUNT` only if the allocation requires one. Default:
one GPU per job, one shard, four CPU threads, 32 GB system RAM. Increase shards
and `TS_MAX_PARALLEL` only if approved GPU availability permits it.

## Separate A3 Python environment and offline model artifacts

A2 used a separate Conda environment and offline model transfer. A3 needs its
own environment (`traitscope-a3`), because A3's dependency ranges differ from A2.
Install on an authorized CPU job as Bar did, not a heavy task on the login node.
Python 3.11 or 3.12 is a sensible starting point (software fixtures tested on
3.11); install the CUDA-compatible PyTorch build verified for the allocated
GPU and driver, then both probing requirements files. Do not assume identical
library versions or reuse A2's RoBERTa cache.

Before real submission, on an approved network-enabled staging computer, cache
the immutable revision `1cfa9a7208912126459214e8b04321603b3df60c` of
`Qwen/Qwen3-4B` for both model and tokenizer, as specified in
[Architecture 1's configuration](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/6082e68211fd9c2264be98dcc8fca72a21b5c827/architecture_1/configs/base.json)
and used by its loader. This is a configured revision, not proof that A1 or
A3 has run it. Confirm the pin with the team. Use
`huggingface_hub.snapshot_download(repo_id=..., revision=...)`
with an explicit cache root, retaining the `hub` cache structure, snapshots,
blobs and symlinks. Transfer the cache with `rsync -av` to `$TS_HF_HOME/hub/`
on the cluster. This is model-only staging, never a transfer of PANDORA to an
external service. The private extraction YAML must contain the exact approved
model and tokenizer commits. Do not substitute a moving tag, arbitrary
checkpoint, or invent revision hashes.

`bar_common.sh` loads Anaconda and the A3 environment on every job, points
Hugging Face to the private cache, sets `HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO` (the mitigation for A2's first
failed offline job) and limits BLAS threads to the allocated CPUs. Model loads
enforce `local_files_only=True`, so a missing cache fails rather than trying
to access the internet from a GPU job. The actual A3 CUDA, bitsandbytes and
checkpoint compatibility is still unverified until authorized smoke.

Prepare private settings with `cp -n` from the YAML and approval template;
record the real approval details and resolved config digests before execution.
The explicit `canonical_manifest_source` value must be the actual absolute
path obtained using `realpath "$TS_BAR_MANIFEST_DIR"` (not a literal `$HOME`
expression). The approved canonical hash is above. Set `private_root` to the
real absolute `TS_PRIVATE`; do not self-approve steward or test permissions.
The required PANDORA Reddit deletion/removal check is still a supervisor/data
governance decision as recorded in the shared benchmark protocol.

```sh
cp -n configs/probing/extract_qwen4b.yaml "$TS_CONFIG"
cp -n configs/probing/approval.template.json "$TS_APPROVAL"
chmod 600 "$TS_CONFIG" "$TS_APPROVAL"
# After environment installation, and only using the private resolved config:
source "$TS_ENV_SETUP"
python -m src.probing config-hashes --config "$TS_CONFIG" --probe-config "$TS_PROBE_CONFIG"
python -m pytest -q tests/probing      # synthetic fixture tests only
bash cluster/probing/submit.sh --dry-run # prints planned jobs, submits nothing
```

## After explicit real RUN authorization (not part of PREPARE)

The steward authorizes read-only access to the exact canonical source and
projection. After the user's real-run authorization, and only after the
operator records real authorization and supplies the approved settings:

```sh
# TS_AUTHORIZATION must have the exact explicit authorization from the user.
bash cluster/probing/launch.sh partition-team-manifest --source "$TS_BAR_MANIFEST_DIR"
# Steward verifies the resulting projection hash and records frozen_manifest_sha256.
bash cluster/probing/submit.sh --submit
```

The single scheduler implementation validates approved configuration and
train/validation manifest integrity before submission. It schedules a ten-
train-author real GPU smoke, then train extraction, validation extraction,
and fit/controls via `afterok` dependencies. A failed smoke blocks the later
jobs. Real model extraction uses all six layers in one forward pass per
chunk. Features and shuffle iterations are restartable. A3 fit requests GPU
because the random-weight control may need one; the shuffle computation is
CPU-bound. Set `TS_PRECISION_DIAGNOSTIC=1` only when the diagnostic is approved.
Random-weight, GTE comparisons and held-out evaluation retain their existing
approval and provenance gates. Held-out is never submitted by this pipeline.

If a submission fails after some jobs have been accepted, inspect the printed
job IDs and `squeue` before retrying; do not blindly submit duplicate jobs.
See [the main runbook](architecture3_runbook.md) for the individual commands,
resume, selection lock and separately authorized held-out test.

## Planning estimate (not a measurement)

For one RTX 4090-class GPU and four allocated CPU threads, assume 972 train /
validation authors (about 1 million words). The earlier NF4 pilot planning
reference in `architecture3_results.md` was about 14.5 seconds/author on a
GTX 1080 Ti, i.e. 3.9 hours for primary extraction alone. A hypothetical
2–5× speedup on the 4090 would imply about 0.8–2 hours plus initialization
and I/O; this is an assumption, not a measured speedup. The random-weight
control is another GPU pass of roughly similar order, not necessarily identical
because it uses a different precision. The 100 shuffle iterations repeat 6 layers × 13 alphas:
7,800 multi-output Ridge fits. At an assumed 0.25–2 seconds per fit this alone
is about 0.5–4.3 hours, plus selection, metrics, bootstrap and plots. A
reasonable planning window for the full compute pipeline is 3–9 hours,
potentially longer if the CPU or GPU is slower. Initial environment/cache
staging and Slurm queue time are additional; held-out waits for separate
authorization. The actual `real_smoke.json` gives measured mean seconds per
author and peak VRAM. Use that telemetry and the first shuffle iterations to
replace the assumptions before committing to an ETA. No empirical A3 runtime
or GPU performance is claimed in PREPARE.
