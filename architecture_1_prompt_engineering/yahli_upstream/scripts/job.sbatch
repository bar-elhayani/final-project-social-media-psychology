#!/usr/bin/env bash
#SBATCH --job-name=traits-a1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/dev/null
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
bash scripts/gpu.sh "$@" >> "${A1_PRIVATE:?}/slurm-$SLURM_JOB_ID.log" 2>&1
