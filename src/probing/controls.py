"""Selection-aware joint shuffle null and Gaussian proxy."""
import numpy as np
from .probe import select,prepare_ridge_grid
from .evaluate import corr,macro,impute
from .util import *

def shuffled(y,seed):
    return y[np.random.default_rng(seed).permutation(len(y))]

def selection_scores(p,z,mean):
    return {name:macro([corr(z[:,j],impute(a,mean)[0][:,j]) for j in range(5)]) for name,a in p.items()}

def shuffle_control(train,y,val,z,alphas,runs=100,seed=42,observed=None,progress=None,previous=None):
    require(runs>0,"Invalid number of shuffle runs")
    records=list(previous or [])
    prepared=prepare_ridge_grid(train,val) if len(records)<runs else None
    for i in range(len(records),runs):
        # Only train labels shuffled; validation labels kept intact.
        selection,out,_=select(train,shuffled(y,seed+i),val,z,alphas,prepared=prepared)
        item={"seed":seed+i,"selected":selection_scores(out,z,y.mean(axis=0)),"layers":selection["layer_macro"],"layer_traits":{l:{t:b["pearson"] for t,b in s.items()} for l,s in selection["by_layer"].items()}}
        records.append(item)
        if progress: progress(records)
    empirical={}
    for name,score in (observed or {}).items():
        valid=[r["selected"][name] for r in records if r["selected"][name] is not None]
        empirical[name]=None if score is None or not valid else (1+sum(x>=score for x in valid))/(len(valid)+1)
    return {"runs":records,"empirical_upper_tail":empirical}

def gaussian_features(shape,seed):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)

def precision_cosine(a,b):
    require(a.shape==b.shape and a.ndim==3,"Precision feature mismatch")
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    require(np.isfinite(a).all() and np.isfinite(b).all() and (den>0).all(),"Invalid precision diagnostic")
    return {"per_layer_mean":((a*b).sum(axis=-1)/den).mean(axis=0).tolist(),"n":len(a)}
