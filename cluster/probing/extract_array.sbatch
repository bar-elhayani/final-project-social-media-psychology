#!/usr/bin/env bash
#SBATCH --job-name=traitscope-a3-extract
set -euo pipefail
bash cluster/probing/launch.sh extract --split "$TS_SPLIT" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$TS_SHARDS"
