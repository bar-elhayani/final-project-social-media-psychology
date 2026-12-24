#!/bin/bash
#SBATCH --job-name=ts-a3-batchdiag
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
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -u - <<'PY'
import json, os
from pathlib import Path
import numpy as np
import torch
from src.probing.util import yaml_config
from src.probing.extract import FrozenQwen
from src.probing.pool import chunks

cfg = yaml_config(Path(os.environ['TS_CONFIG']))
print('CUBLAS_WORKSPACE_CONFIG', os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'TF32', torch.backends.cuda.matmul.allow_tf32)
model = FrozenQwen(cfg)
texts = [[f'Fictional example {j}: I practice {subject} on weekends and write notes about what I learned.'
          for j in range(66)] for subject in ('gardening','astronomy','reading')]
seq=chunks(model.tokenize(texts[0]),cfg['chunk_tokens'])
print('A3_DIAG_CHUNKS',json.dumps([len(x) for x in seq]))

def comparison(name,a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    d=np.abs(a-b); ok=np.isclose(a,b,rtol=cfg['repeat_rtol'],atol=cfg['repeat_atol'])
    per=[]
    for j,layer in enumerate(cfg['layers']):
        u=a[:,j,:]; v=b[:,j,:]; e=d[:,j,:]
        cos=np.sum(u*v,axis=-1)/(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1))
        per.append({'layer':layer,'max_abs':float(e.max()),'p99_abs':float(np.quantile(e,.99)),
                    'rmse':float(np.sqrt(np.mean(e**2))), 'fraction_outside_tolerance':float(1-ok[:,j,:].mean()),
                    'min_cosine':float(cos.min())})
    print('A3_DIAG_COMPARE',json.dumps({'name':name,'allclose':bool(ok.all()),'per_layer':per}),flush=True)

batch,_=model.forward(seq[:2])
repeated,_=model.forward(seq[:2])
singles=np.concatenate([model.forward([chunk])[0] for chunk in seq[:2]],axis=0)
comparison('same_batch_repeat',batch,repeated)
comparison('batch_vs_individual_chunks',batch,singles)
reference=np.stack([model.extract(text)[0] for text in texts])
grouped=np.stack([v for v,_ in model.extract_many(texts)])
comparison('cross_author_batch_vs_individual',grouped,reference)
print('A3_BATCH_DIAGNOSTIC_EXECUTED')
PY
