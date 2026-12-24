#!/bin/bash
#SBATCH --job-name=ts-a1-verify
#SBATCH --partition=main
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -eo pipefail
umask 077

A1_ROOT="$HOME/traitscope-a1"
export A1_PRIVATE="$A1_ROOT/private"
export A1_MANIFEST="$HOME/traitscope/manifest/approved"
export A1_DIGEST=2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962
export HF_HOME="$A1_ROOT/hf_cache" HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

cd "$A1_ROOT/repo"
module load anaconda
source activate "$A1_ROOT/env"
python -m pip check
python -m unittest discover -s tests -v
bash scripts/gpu.sh check
printf '\nA1_SETUP_OK\n'

# Fetch the pinned public model only, without accessing the private manifest in the downloader.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
mkdir -p "$HF_HOME"
df -h "$HF_HOME"
python - <<'PY'
from common import CFG
from huggingface_hub import snapshot_download
path = snapshot_download(
    CFG['model'], revision=CFG['revision'],
    allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'],
    max_workers=4,
)
print('Cached model snapshot:', path)
PY
printf '\nA1_MODEL_CACHE_OK\n'
