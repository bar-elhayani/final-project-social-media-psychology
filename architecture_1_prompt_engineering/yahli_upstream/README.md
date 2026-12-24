# TraitScope A1 • BGU cluster runbook

Run from this directory on Linux. Use scripts/bar.sbatch for every phase. This version targets the existing Python 3.11 Qwen3-4B environment (torch 2.7.1 cu126, Transformers 4.53.3, NF4). Leave Bar's Python environment separate. The Colab notebook is outside this cluster workflow.

## 1. Install alongside existing work

On the cluster, keep Bar's repository and local changes intact. Extract TraitScope-A1.zip into a fresh directory, or use the updated architecture_1 folder from Git. Use the same activated Qwen environment and model cache that passed the original synthetic check. In a new environment install requirements.txt and prefetch the pinned revision below on a permitted online node.

```bash
umask 077
export BAR_REPO="$HOME/traitscope/repo"
test -f "$BAR_REPO/src/benchmark/contract.py"
# If missing, point BAR_REPO to a separate approved checkout of branch bar.
# git clone --branch bar --single-branch https://github.com/bar-elhayani/final-project-social-media-psychology.git "$HOME/traitscope/bar-reader"
# export BAR_REPO="$HOME/traitscope/bar-reader"
source "$HOME/traitscope/arch2.env"
export A1_PRIVATE="$HOME/traitscope/runs/a1-fast-v2"
mkdir -p "$A1_PRIVATE"
chmod 700 "$A1_PRIVATE"
export A1_BATCH=8 A1_FAST=1
python -m unittest discover -s tests -v
bash scripts/bar.sbatch check
```

Use Bar's trusted environment file, or export ARCH2_MANIFEST_DIR and ARCH2_MANIFEST_HASH directly using the independently approved value. The standard directory is ~/traitscope/manifest/approved with manifest.json and users.jsonl. See [Bar's environment](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/bar/cluster/arch2/arch2.env.example) and [contract](https://github.com/bar-elhayani/final-project-social-media-psychology/blob/bar/src/benchmark/contract.py). The reader imports Bar's actual load_manifest with require_approved=True. It keeps user_key, ordered segments, OCEAN targets and the official split. It stops on an incompatible release or incomplete records. Never regenerate a digest or edit source files to bypass approval. Only text segments reach Qwen. Keep all outputs outside Git.

Optional cache setup if the model is missing, using the same HF_HOME on both nodes

```bash
python -c "from common import CFG; from huggingface_hub import snapshot_download; snapshot_download(CFG['model'],revision=CFG['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])"
```

## 2. GPU and smoke checks

Use the same GPU type and partition as the successful 4090 job. The command below requests one generic GPU by default. Set GPU_REQUEST to the exact Slurm type followed by :1 if needed. If using a virtualenv, export A1_VENV with its absolute directory. For Conda activate the existing environment before submission. Slurm must export your environment.

```bash
a1submit() {
    sbatch --export=ALL --gpus="${GPU_REQUEST:-1}" --output="$A1_PRIVATE/%x-%j.out" scripts/bar.sbatch "$@"
}
a1submit synthetic
squeue -u "$USER"
```

Wait for completion between phases. Inspect fiction-*/runtime.json, all 25 synthetic paths and any failed calls. Results on these five fixtures measure technical validity only. If memory is tight reduce A1_BATCH to 4 or 1 before smoke. On repeated runtime errors inspect the private logs and rerun synthetic first.

After confirming data access, protocol and missing policy, use the agreed value mean or paired_complete. Set A1_CONTRACT_REVIEWED only after review.

```bash
export A1_POLICY=mean  # change if the team selected paired_complete
export A1_CONTRACT_REVIEWED=yes
a1submit smoke
```

Inspect runs/<approved hash>/smoke under A1_PRIVATE. Review repeat.json for 20 direct generations on one input, runtime.json and complete.json. Require passed=true (at least 95% coverage per condition and 90% exact quote matches overall). Review strict coverage too. Then run

```bash
a1submit pilot
```

Review pilot_he.md and runtime.json under pilot. Check the 30 Train authors, quote relevance and correction rates. Stop for review before Validation. Keep reviewer sheets private.

## 3. Speed and interpretation

Three hours is a target for one Validation and Test pass combined. The script has no 3-hour cutoff. Each Slurm request defaults to eight hours subject to cluster policy. Override with an allowed longer --time at submission if needed. After interruption resubmit the identical phase, keeping the same files, checkout, settings and output root. Completed rows including failures are retained. Use a new private output root after changing settings or code. Only one writer per run.

A1_BATCH=8 groups requests across independent authors with left padding and separate attention masks. One GPU worker splits oversized batches on failure. Timing per request allocates batch time across its members. Use throughput_s_per_user on an uninterrupted pilot, not summed author latency. Multiply by the combined validation and test counts and divide by 3600. Add queue, model loading, evaluation and earlier checks separately. GPU kernels can yield different greedy outputs across batch shapes. Use batch 1 for the sequential reference.

Fast mode keeps C1–C5, all 50 items, 5 mixed blocks, prompt v1, NF4, greedy decoding and 2000 bootstrap samples. It omits extra prompt sensitivity sweeps. For the original sweeps set A1_FAST=0 before smoke in a separate output root, and run validation with --version v1, E2, P2, D2 and Q2 sequentially before freeze. Never choose settings from Test.

C3 and C4 share evidence and profiles. C5 has a separate cache. P requires exactly one reference per verified record. Q permits equivalent JSON forms. After one retry only otherwise valid none conflicts become neutral 3 with status ok_protocol_corrected. Raw calls and changes stay private. Report strict_coverage and protocol_coverage together with corrected_items and mean_abs_score_shift. The evaluator uses protocol coverage. Check export status mapping with the team before combining predictions.

## 4. Authorized final stages only

Submit each line separately after the previous job succeeds. Wait for team configuration lock before Test. Freeze and report need no GPU and may run in an approved CPU allocation.

```bash
a1submit validation --approved
bash scripts/bar.sbatch freeze --approved
a1submit test --approved --team-locked
bash scripts/bar.sbatch report --approved --team-locked
```

Look in runs/<approved hash>/test for C1.csv through C5.csv, evaluation.json and results.md. No push of raw outputs. If validation has no eligible C4 correlation, investigate training diagnostics rather than forcing a freeze.
