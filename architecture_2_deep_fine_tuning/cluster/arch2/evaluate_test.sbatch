#!/bin/bash
#SBATCH --job-name=ts-test
#SBATCH --partition=main
#SBATCH --time=0-00:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Only after model selection is finished: sbatch ... evaluate_test.sbatch <run-dir>
RUN_DIR="${1:?usage: sbatch ... evaluate_test.sbatch <run-dir>}"
source "${SLURM_SUBMIT_DIR}/cluster/arch2/common.sh"
python -m src.finetune.cli evaluate-test --run-dir "$RUN_DIR" --confirm-final-test --save-predictions \
  --manifest-dir "$ARCH2_MANIFEST_DIR" --manifest-hash "$ARCH2_MANIFEST_HASH" \
  --encoder-dir "$ARCH2_ENCODER_DIR" --tokenizer-dir "$ARCH2_TOKENIZER_DIR"
