#!/usr/bin/env bash
#SBATCH --job-name=traitscope-a3-smoke
set -euo pipefail
umask 077
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash cluster/probing/launch.sh smoke
