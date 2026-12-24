#!/usr/bin/env bash
# Sourced by launch.sh for every authorized job. The model cache and A3
# environment are separate from Architecture 2. No network or jobs here.
: "${TS_REPO:?A3 repository path needed}"
: "${TS_CONDA_ENV:?A3 Conda environment needed}"
: "${TS_HF_HOME:?A3 Hugging Face cache needed}"
_ts_nounset=0
case "$-" in *u*) _ts_nounset=1; set +u;; esac
module load anaconda
source activate "$TS_CONDA_ENV"
if [[ "$_ts_nounset" == 1 ]]; then set -u; fi
unset _ts_nounset
export HF_HOME="$TS_HF_HOME" HF_HUB_CACHE="$TS_HF_HOME/hub"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
# Required for deterministic CuBLAS operations with CUDA >= 10.2.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${TS_CPU_THREADS:-4}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
umask 077
cd "$TS_REPO"
