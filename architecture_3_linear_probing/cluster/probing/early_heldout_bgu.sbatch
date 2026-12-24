#!/bin/bash
#SBATCH --job-name=traitscope-a3-test
#SBATCH --partition=main
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -eo pipefail
umask 077
source "$HOME/traitscope-a3-private/arch3.env"
cd "$TS_REPO"
source "$TS_ENV_SETUP"
export TS_AUTHORIZATION='RUN REAL EXPERIMENTS'
unset TS_GTE_PREDICTIONS
python -m pytest -q tests/probing
RUN_ID=$(python - <<'PY'
import os
from pathlib import Path
from src.probing.util import read_json
p=Path(os.environ["TS_PRIVATE"])/"a3-early-approval.json"
print(read_json(p)["locked_run_id"])
PY
)
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash cluster/probing/launch.sh heldout --team-approval "$TS_PRIVATE/a3-early-approval.json" --a3-early-run-id "$RUN_ID"
printf '\nA3_EARLY_HELDOUT_COMPLETED\n'
