#!/bin/bash
#SBATCH --job-name=ts-a3-verify
#SBATCH --partition=main
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -eo pipefail
umask 077
source "$HOME/traitscope-a3-private/arch3.env"
unset TS_AUTHORIZATION
source "$TS_ENV_SETUP"
python -m pip check
for f in cluster/probing/*.sh cluster/probing/*.sbatch cluster/probing/bar.env.example; do bash -n "$f"; done
python -m pytest -q tests/probing
python -m src.probing config-hashes --config "$TS_CONFIG" --probe-config "$TS_PROBE_CONFIG"
python -m src.probing prepare --config "$TS_CONFIG" --probe-config "$TS_PROBE_CONFIG" --state "$TS_PRIVATE/readiness.json"
python -m pip freeze > "$TS_PRIVATE/environment-freeze.txt"
bash cluster/probing/submit.sh --dry-run
printf '\nA3_PREPARE_OK\n'
