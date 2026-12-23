#!/usr/bin/env bash
# Dry-run by default. No jobs or downloads unless both --submit and exact authorization provided.
set -euo pipefail
mode="${1:---dry-run}"
[[ "$mode" == --dry-run || "$mode" == --submit ]] || exit 2
if [[ "$mode" == --submit ]]; then
  [[ "${TS_AUTHORIZATION:-}" == "RUN REAL EXPERIMENTS" ]] || { echo "Real submission denied"; exit 2; }
  : "${TS_PARTITION:?approved partition required}"
  : "${TS_ACCOUNT:?approved account required}"
  : "${TS_PRIVATE:?approved private root required}"
  : "${TS_MANIFEST:?approved manifest required}"
  : "${TS_APPROVAL:?approved JSON required}"
  : "${TS_CONFIG:?approved config required}"
  bash cluster/probing/launch.sh manifest-check
fi
shards="${TS_SHARDS:-4}"
[[ "$shards" =~ ^[1-9][0-9]*$ ]] || exit 2
logdir="${TS_PRIVATE:-/approved/private/traitscope}/logs"
resources=(--partition="${TS_PARTITION:-APPROVED_PARTITION}" --account="${TS_ACCOUNT:-APPROVED_ACCOUNT}" --gres="${TS_GRES:-gpu:1}" --mem="${TS_MEM:-32G}" --time="${TS_TIME:-08:00:00}" --output="$logdir/%x-%A_%a.out")
if [[ "$mode" == --dry-run ]]; then
  printf 'DRY RUN: sbatch %q ' "${resources[@]}"; printf '%s\n' "--array=0-$((shards-1)) --export=ALL,TS_SPLIT=train,TS_SHARDS=$shards cluster/probing/extract_array.sbatch"
  printf '%s\n' "Validation array: same configuration, TS_SPLIT=validation; dependency afterok:TRAIN_ID"
  printf '%s\n' "Fit/controls: dependency afterok:VALIDATION_ID; GPU requested for possible random-weight control and precision diagnostic."
  exit 0
fi
mkdir -p "$logdir"
train=$(sbatch --parsable "${resources[@]}" --array="0-$((shards-1))" --export="ALL,TS_SPLIT=train,TS_SHARDS=$shards" cluster/probing/extract_array.sbatch)
val=$(sbatch --parsable "${resources[@]}" --dependency="afterok:${train%%;*}" --array="0-$((shards-1))" --export="ALL,TS_SPLIT=validation,TS_SHARDS=$shards" cluster/probing/extract_array.sbatch)
fit=$(sbatch --parsable "${resources[@]}" --dependency="afterok:${val%%;*}" cluster/probing/fit_controls.sbatch)
printf 'Submitted train=%s validation=%s fit_controls=%s\n' "$train" "$val" "$fit"
