"""Lossless chunks and float32 weighted masked pooling."""
import numpy as np
from .util import require

def chunks(ids, limit=512):
    require(bool(ids) and limit>0,"Empty token sequence or invalid budget")
    out=[ids[i:i+limit] for i in range(0,len(ids),limit)]
    require([t for c in out for t in c]==ids,"Token coverage failure")
    return out

def pad(batch, pad_id):
    require(bool(batch) and all(len(c)>0 for c in batch),"Empty chunk")
    n=max(map(len,batch))
    ids=np.full((len(batch),n),pad_id,dtype=np.int64)
    mask=np.zeros_like(ids)
    for i,c in enumerate(batch): ids[i,:len(c)]=c; mask[i,:len(c)]=1
    return ids,mask

def masked_mean(h, mask):
    h=np.asarray(h,dtype=np.float32)
    mask=np.asarray(mask,dtype=bool)
    require(h.ndim==3 and h.shape[:2]==mask.shape,"Hidden/mask shape mismatch")
    weights=mask.sum(axis=1)
    require(bool((weights>0).all()),"Empty attention mask")
    return np.where(mask[:,:,None],h,0).sum(axis=1,dtype=np.float32)/weights[:,None].astype(np.float32),weights

def aggregate(vectors,weights):
    v=np.asarray(vectors,dtype=np.float32); w=np.asarray(weights,dtype=np.float32)
    require(v.ndim>=2 and len(v)==len(w) and bool((w>0).all()),"Invalid chunk weights")
    result=np.tensordot(w,v,axes=1)/w.sum()
    require(np.isfinite(result).all(),"Nonfinite features")
    return result.astype(np.float32)
