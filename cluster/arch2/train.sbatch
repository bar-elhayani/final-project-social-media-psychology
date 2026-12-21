#!/bin/bash
#SBATCH --job-name=ts-train
#SBATCH --partition=main
#SBATCH --time=0-06:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --requeue
# One variant per job: sbatch ... cluster/arch2/train.sbatch frozen|partial|lora
# Submitting the same variant again resumes its run directory.
MODE="${1:?usage: sbatch ... train.sbatch frozen|partial|lora}"
source "${SLURM_SUBMIT_DIR}/cluster/arch2/common.sh"
[ -n "$ARCH2_MANIFEST_HASH" ] || { echo "ARCH2_MANIFEST_HASH is empty"; exit 1; }

RUN_DIR="$ARCH2_RUNS/${MODE}_seed${ARCH2_SEED}_${ARCH2_MANIFEST_HASH:0:8}"
echo "run directory: $RUN_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m src.finetune.cli train --mode "$MODE" \
  --manifest-dir "$ARCH2_MANIFEST_DIR" --manifest-hash "$ARCH2_MANIFEST_HASH" \
  --encoder-dir "$ARCH2_ENCODER_DIR" --tokenizer-dir "$ARCH2_TOKENIZER_DIR" \
  --output-dir "$RUN_DIR" --device cuda --precision "$ARCH2_PRECISION" \
  --seed "$ARCH2_SEED" --physical-batch-size "$ARCH2_PHYSICAL_BATCH"
