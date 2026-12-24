#!/bin/bash
#SBATCH --job-name=ts-a3-synthetic
#SBATCH --partition=main
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -eo pipefail
umask 077
source "$HOME/traitscope-a3-private/arch3.env"
unset TS_AUTHORIZATION
source "$TS_ENV_SETUP"
# No real manifest, participant text, labels, training or model selection are opened.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -u - <<'PY'
import json, os
from pathlib import Path
import torch
from src.probing.util import yaml_config
from src.probing.extract import FrozenQwen, real_smoke

assert torch.cuda.is_available(), 'CUDA unavailable'
print('torch', torch.__version__, 'CUDA', torch.version.cuda)
cfg = yaml_config(Path(os.environ['TS_CONFIG']))
# Fictional multi-chunk records approximate the benchmark word budget without copying it.
subjects = ['gardening', 'astronomy', 'reading', 'hiking', 'cooking', 'painting',
            'history', 'photography', 'baking', 'walking']
texts = [[f'Fictional example {j}: I practice {subject} on weekends and write notes about what I learned.'
          for j in range(66)] for subject in subjects]
model = FrozenQwen(cfg)
result = real_smoke(model, texts)
print('A3_SYNTHETIC_ONLY', json.dumps(result))
print('A3_SYNTHETIC_OK')
PY
