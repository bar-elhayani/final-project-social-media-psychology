#!/bin/bash
#SBATCH --job-name=ts-feasibility
#SBATCH --partition=main
#SBATCH --time=0-01:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Synthetic data only. Submit with: sbatch --gpus=<type>:1 --output=<logs>/%x-%j.out cluster/arch2/feasibility.sbatch
source "${SLURM_SUBMIT_DIR}/cluster/arch2/common.sh"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "cuda build", torch.version.cuda, "available", torch.cuda.is_available())
print("transformers", transformers.__version__, "peft", peft.__version__)
assert torch.cuda.is_available(), "no CUDA device"
x = torch.ones(4, 4, device="cuda"); print("GPU arithmetic ok:", float((x @ x).sum()))
print("bf16 supported:", torch.cuda.is_bf16_supported(), "arch list:", torch.cuda.get_arch_list())
PY

echo "=== tests (MPS tests are skipped on this node)"
TRAITSCOPE_ROBERTA_DIR="$ARCH2_TOKENIZER_DIR" TRAITSCOPE_ENCODER_DIR="$ARCH2_ENCODER_DIR" \
TRAITSCOPE_REQUIRE_ROBERTA=1 TRAITSCOPE_REQUIRE_PRETRAINED=1 \
  python -m unittest discover -s tests/finetune -t tests/finetune -v \
  || echo "TESTS FAILED: check the log before training"

mkdir -p "$ARCH2_RUNS/feasibility"
for precision in fp32 fp16; do
  echo "=== feasibility $precision"
  python -m src.finetune.feasibility --encoder-dir "$ARCH2_ENCODER_DIR" --precision "$precision" \
    --chunks-per-user 3 4 6 8 \
    --output "$ARCH2_RUNS/feasibility/${SLURM_JOB_ID}_${precision}.json" "$@"
done
