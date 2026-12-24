#!/usr/bin/env bash
#SBATCH --job-name=traitscope-a3-fast
#SBATCH --time=08:00:00
#SBATCH --requeue
set -euo pipefail
umask 077
[[ "${TS_AUTHORIZATION:-}" == "RUN REAL EXPERIMENTS" ]] || { echo "PREPARE: no real jobs"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo 'Fast single-allocation run: four-hour target, no artificial timeout; held-out requires separate approval.'
exec bash cluster/probing/launch.sh run
