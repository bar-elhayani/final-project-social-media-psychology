#!/bin/bash
#SBATCH --job-name=ts-a1-trainpilot
#SBATCH --partition=main
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -eo pipefail
umask 077
[[ "${1:-}" == smoke || "${1:-}" == pilot ]] || { echo 'Choose smoke or pilot; validation/test not enabled.'; exit 2; }
A1_ROOT="$HOME/traitscope-a1"
cd "$A1_ROOT/repo"
module load anaconda
source activate "$A1_ROOT/env"
export HF_HOME="$A1_ROOT/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export A1_PRIVATE="$A1_ROOT/private"
export A1_MANIFEST="$HOME/traitscope/manifest/approved"
export A1_DIGEST=2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962
# Primary policy retains the full requested roster; paired-complete sensitivity remains reported.
export A1_POLICY=mean A1_CONTRACT_REVIEWED=yes
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash scripts/gpu.sh check
bash scripts/gpu.sh "$1"
