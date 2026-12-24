#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${TS_PRIVATE:?approved private directory required}"
: "${TS_MANIFEST:?approved manifest directory required}"
: "${TS_APPROVAL:?approval JSON required}"
: "${TS_CONFIG:?resolved extraction config required}"
: "${TS_AUTHORIZATION:?explicit RUN authorization required}"
[[ "$TS_AUTHORIZATION" == "RUN REAL EXPERIMENTS" ]] || { echo "PREPARE: no real jobs"; exit 2; }
if [[ -n "${TS_ENV_SETUP:-}" ]]; then source "$TS_ENV_SETUP"; fi
PY="${TS_PYTHON:-python}"
COMMON=(--private-root "$TS_PRIVATE" --manifest "$TS_MANIFEST" --approval "$TS_APPROVAL" --config "$TS_CONFIG" --authorize "$TS_AUTHORIZATION")
if [[ -n "${TS_PROBE_CONFIG:-}" ]]; then COMMON+=(--probe-config "$TS_PROBE_CONFIG"); fi
if [[ -n "${TS_GTE_PREDICTIONS:-}" ]]; then COMMON+=(--gte-predictions "$TS_GTE_PREDICTIONS"); fi
if [[ -n "${TS_RANDOM_CONTROL:-}" ]]; then COMMON+=(--random-control "$TS_RANDOM_CONTROL"); fi
"$PY" -m src.probing "${1:-run}" "${COMMON[@]}" "${@:2}"
