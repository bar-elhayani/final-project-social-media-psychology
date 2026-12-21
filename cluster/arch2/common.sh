# Sourced by the job scripts.
set -eo pipefail
ARCH2_ENV_FILE="${ARCH2_ENV_FILE:-$HOME/traitscope/arch2.env}"
[ -f "$ARCH2_ENV_FILE" ] || { echo "settings file not found: $ARCH2_ENV_FILE"; exit 1; }
source "$ARCH2_ENV_FILE"
module load anaconda
source activate "$ARCH2_CONDA_ENV"
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$ARCH2_REPO"
umask 077
