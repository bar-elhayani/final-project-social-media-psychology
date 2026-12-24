#!/bin/bash
#SBATCH --job-name=ts-a1-fast
#SBATCH --partition=main
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=0-3
set -eo pipefail
umask 077
A1_ROOT="$HOME/traitscope-a1"
cd "$A1_ROOT/repo"
module load anaconda
source activate "$A1_ROOT/env"
export HF_HOME="$A1_ROOT/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python -u "$A1_ROOT/a1_fast.py" run "$SLURM_ARRAY_TASK_ID" 4
