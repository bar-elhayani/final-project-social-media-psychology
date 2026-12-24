#!/usr/bin/env bash
#SBATCH --job-name=a1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${A1_PRIVATE:?set private output directory}"
mkdir -p "$A1_PRIVATE"
export A1_SOURCE=bar A1_BATCH="${A1_BATCH:-8}" A1_FAST="${A1_FAST:-1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=42
if [[ -n "${A1_VENV:-}" ]]; then source "$A1_VENV/bin/activate"; fi
if [[ "${1:-}" == synthetic ]]; then
    exec python -u synthetic_matrix.py
fi
: "${ARCH2_MANIFEST_HASH:?load Bar approved manifest hash}"
exec bash scripts/gpu.sh "$@"
