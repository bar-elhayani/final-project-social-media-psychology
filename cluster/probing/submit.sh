#!/usr/bin/env bash
# One scheduler implementation; safe dry-run by default.
set -euo pipefail
mode="${1:---dry-run}"
[[ "$mode" == --dry-run || "$mode" == --submit ]] || exit 2
if [[ "$mode" == --submit ]]; then
    [[ "${TS_AUTHORIZATION:-}" == "RUN REAL EXPERIMENTS" ]] || { echo "Real submission denied"; exit 2; }
    if [[ -n "${TS_ENV_SETUP:-}" ]]; then source "$TS_ENV_SETUP"; fi
    exec "${TS_PYTHON:-python}" -m src.probing.slurm --submit
fi
exec "${TS_PYTHON:-python}" -m src.probing.slurm
