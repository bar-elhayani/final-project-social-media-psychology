#!/bin/bash
#SBATCH --job-name=ts-a1-diagnose
#SBATCH --partition=main
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -eo pipefail
umask 077

A1_ROOT="$HOME/traitscope-a1"
cd "$A1_ROOT/repo"
module load anaconda
source activate "$A1_ROOT/env"
export HF_HOME="$A1_ROOT/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Only synthetic data is used; do not pass any private manifest variables to this job.
unset A1_PRIVATE A1_MANIFEST A1_DIGEST A1_CONTRACT_REVIEWED A1_POLICY

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import torch
print('torch', torch.__version__, 'CUDA build', torch.version.cuda, 'available', torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA is unavailable'
x = torch.ones((4, 4), device='cuda')
print('GPU arithmetic:', float((x @ x).sum()))
PY
python -m unittest discover -s tests -v
python -u diagnose_synthetic.py
printf '\nA1_DIAGNOSTIC_EXECUTED\n'
