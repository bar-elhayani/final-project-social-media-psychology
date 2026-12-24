"""Provisional GTE Ridge adapter using teammate-produced embeddings.
No alternative model is silently downloaded or substituted.
"""
import numpy as np
from .util import *
from .probe import select
from .evaluate import write_predictions

def load_embeddings(path,ids,fingerprint,split):
    side=read_json(path.with_suffix(".run.json"))
    require(side.get("manifest_sha256")==fingerprint and side.get("split")==split and side.get("file_sha256")==file_hash(path) and side.get("method")=="GTE" and bool(side.get("model_id")) and bool(side.get("model_revision")),"GTE embedding provenance mismatch")
    with np.load(path,allow_pickle=False) as z:
        matrix=z["features"]; source_ids=z["user_ids"].tolist()
    require(matrix.ndim==2 and len(matrix)==len(source_ids)==len(ids) and len(set(source_ids))==len(ids) and set(source_ids)==set(ids) and np.isfinite(matrix).all(),"GTE feature cohort/shape mismatch")
    ix={u:i for i,u in enumerate(source_ids)}
    return matrix[[ix[u] for u in ids]],side

def provisional_gte(train_path,val_path,mt,mv,y,z,fingerprint,alphas):
    a,ta=load_embeddings(train_path,[r["user_id"] for r in mt],fingerprint,"train")
    b,va=load_embeddings(val_path,[r["user_id"] for r in mv],fingerprint,"validation")
    require(ta["model_id"]==va["model_id"] and ta["model_revision"]==va["model_revision"] and a.shape[1]==b.shape[1],"GTE model or feature dimension mismatch")
    result,preds,_=select(a[:,None,:],y,b[:,None,:],z,alphas,layers=(0,))
    return result,preds["selected_per_trait"],{"model_id":ta["model_id"],"model_revision":ta["model_revision"],"status":"provisional compatible Ridge over supplied GTE embeddings; team evaluator required"}
