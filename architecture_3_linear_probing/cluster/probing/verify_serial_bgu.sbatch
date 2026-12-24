#!/bin/bash
#SBATCH --job-name=ts-a3-serial
#SBATCH --partition=main
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -eo pipefail
umask 077
source "$HOME/traitscope-a3-private/arch3.env"
unset TS_AUTHORIZATION
cd "$TS_REPO"
# No approved real runs exist yet; preserve the original fast YAML separately.
SERIAL="$TS_PRIVATE/extract_serial.yaml"
if [ ! -e "$SERIAL" ]; then cp configs/probing/extract_qwen4b_serial.yaml "$SERIAL"; fi
cmp -s configs/probing/extract_qwen4b_serial.yaml "$SERIAL" || { echo 'Serial config mismatch; inspect privately.'; exit 2; }
chmod 600 "$SERIAL"
if ! grep -Fxq 'export TS_CONFIG="$TS_PRIVATE/extract_serial.yaml"' "$TS_PRIVATE/arch3.env"; then
  printf '\n%s\n' 'export TS_CONFIG="$TS_PRIVATE/extract_serial.yaml"' >> "$TS_PRIVATE/arch3.env"
fi
export TS_CONFIG="$SERIAL"
source "$TS_ENV_SETUP"
python -m pytest -q tests/probing
python -m src.probing config-hashes --config "$TS_CONFIG" --probe-config "$TS_PROBE_CONFIG"
# Uses only public pinned model and fictional input; no source or projection opened.
bash -n cluster/probing/synthetic_bgu.sbatch
bash cluster/probing/synthetic_bgu.sbatch
printf '\nA3_SERIAL_VERIFIED\n'
