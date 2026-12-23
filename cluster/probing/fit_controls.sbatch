#!/usr/bin/env bash
#SBATCH --job-name=traitscope-a3-fit
set -euo pipefail
bash cluster/probing/launch.sh verify-features
bash cluster/probing/launch.sh fit
bash cluster/probing/launch.sh controls
if [[ "${TS_PRECISION_DIAGNOSTIC:-0}" == 1 ]]; then bash cluster/probing/launch.sh precision; fi
bash cluster/probing/launch.sh lock
