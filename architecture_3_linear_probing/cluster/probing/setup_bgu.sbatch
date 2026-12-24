#!/bin/bash
#SBATCH --job-name=ts-a3-prepare
#SBATCH --partition=main
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -eo pipefail
umask 077

TS_REPO="$HOME/traitscope-a3/repo"
TS_PRIVATE="$HOME/traitscope-a3-private"
mkdir -p "$TS_PRIVATE/logs"
cd "$TS_REPO"
# First-time private settings. Never overwrite any existing private approvals.
if [ ! -e "$TS_PRIVATE/arch3.env" ]; then
  cp cluster/probing/bar.env.example "$TS_PRIVATE/arch3.env"
  cat >> "$TS_PRIVATE/arch3.env" <<'ENV'

# Bar's verified A1 cache contains the same pinned public Qwen snapshot.
# Reuse it offline; A3 code, Python environment, private configuration and outputs remain isolated.
export TS_CONDA_ENV="$HOME/traitscope-a3/env"
export TS_HF_HOME="$HOME/traitscope-a1/hf_cache"
export TS_GPU_TYPE=rtx_4090
ENV
fi
chmod 600 "$TS_PRIVATE/arch3.env"
source "$TS_PRIVATE/arch3.env"
unset TS_AUTHORIZATION
cp -n configs/probing/extract_qwen4b.yaml "$TS_CONFIG"
cp -n configs/probing/approval.template.json "$TS_APPROVAL"
chmod 600 "$TS_CONFIG" "$TS_APPROVAL"
# Presence checks only; do not open participant records or model weights.
test -r "$TS_BAR_MANIFEST_DIR/manifest.json"
test -r "$TS_BAR_MANIFEST_DIR/users.jsonl"
echo 'Canonical source present (not opened)'
test -r "$TS_HF_HOME/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c/config.json"
echo 'Pinned Qwen cache present (not opened)'

[[ "$TS_CONDA_ENV" == "$HOME/traitscope-a3/env" ]] || { echo "Existing A3 environment differs; inspect private arch3.env before continuing."; exit 2; }
module load anaconda
if [ ! -x "$TS_CONDA_ENV/bin/python" ]; then
  conda create --yes --prefix "$TS_CONDA_ENV" python=3.11 pip
fi
source activate "$TS_CONDA_ENV"
export PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
python --version
# Known CUDA 12.6 stack already verified by A1 on RTX 4090; all pins satisfy A3 requirements.
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-probing.txt -r requirements-probing-gpu.txt \
  transformers==4.53.3 accelerate==1.8.1 bitsandbytes==0.46.1 safetensors==0.5.3 \
  numpy==1.26.4 scipy==1.15.2 matplotlib==3.10.1
python -m pip check
for f in cluster/probing/*.sh cluster/probing/*.sbatch cluster/probing/bar.env.example; do bash -n "$f"; done
source "$TS_ENV_SETUP"
python -m pytest -q tests/probing
python -m src.probing config-hashes --config "$TS_CONFIG" --probe-config "$TS_PROBE_CONFIG"
python -m src.probing prepare --config "$TS_CONFIG" --probe-config "$TS_PROBE_CONFIG" --state "$TS_PRIVATE/readiness.json"
python -m pip freeze > "$TS_PRIVATE/environment-freeze.txt"
bash cluster/probing/submit.sh --dry-run
printf '\nA3_PREPARE_OK\n'
