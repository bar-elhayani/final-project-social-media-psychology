#!/bin/bash
#SBATCH --job-name=ts-a1-setup
#SBATCH --partition=main
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -eo pipefail
umask 077

A1_ROOT="$HOME/traitscope-a1"
A1_ENV="$A1_ROOT/env"
export A1_PRIVATE="$A1_ROOT/private"
export A1_MANIFEST="$HOME/traitscope/manifest/approved"
export A1_DIGEST=2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962
export PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1

cd "$A1_ROOT/repo"
module load anaconda
if [ ! -x "$A1_ENV/bin/python" ]; then
  conda create --yes --prefix "$A1_ENV" python=3.11 pip
fi
source activate "$A1_ENV"
python --version
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
bash scripts/gpu.sh check
printf '\nA1_SETUP_OK\n'
