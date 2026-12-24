"""Regression evaluation with fixed populations and explicit undefined metrics."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata
from .util import *
from .manifest import write_csv, rows

PRED_FIELDS=("user_id","split","method","run_id",*TRAITS,"calibrated","status","runtime_s")
STATUSES={"ok","ok_repaired","invalid_output","runtime_error","insufficient_text"}
def corr(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    a=a-a.mean(); b=b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return None if den==0 or not np.isfinite(den) else float(np.clip(a@b/den,-1,1))

def macro(vals):
    return None if any(x is None for x in vals) else float(np.mean(vals))

def metrics(y,p):
    require(y.shape==p.shape and y.ndim==2 and y.shape[1]==5 and len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all(),"Invalid evaluation arrays")
    per={}
    for j,t in enumerate(TRAITS):
        a,b=y[:,j],p[:,j]
        per[t]={"pearson":corr(a,b),"spearman":corr(rankdata(a),rankdata(b)),"mae":float(np.abs(a-b).mean()),"rmse":float(np.sqrt(((a-b)**2).mean()))}
    return {"traits":per,"macro":{k:macro([per[t][k] for t in TRAITS]) for k in per["O"]}}

def impute(p,mean):
    a=np.asarray(p,dtype=float).copy()
    valid=np.isfinite(a)&(a>=0)&(a<=100)
    a=np.where(valid,a,mean)
    return a,{"authors":len(a),"complete":int(valid.all(axis=1).sum()),"valid_traits":valid.sum(axis=0).tolist(),"coverage":float(valid.all(axis=1).mean())}

def evaluate(y,p,mean):
    filled,c=impute(p,mean)
    complete=(np.isfinite(p)&(p>=0)&(p<=100)).all(axis=1)
    return {"primary":metrics(y,filled),"coverage":c,"complete_case":metrics(y[complete],p[complete]) if complete.any() else None}

def _values(y,p):
    # Fast bootstrap: Pearson, MAE, RMSE, Spearman with identical row draws.
    m=metrics(y,p)
    return {f"{t}.{k}":v for t,a in [*m["traits"].items(),("macro",m["macro"])] for k,v in a.items()}

def intervals(y,p,draws=2000,seed=42,other=None):
    require(len(y)>1 and draws>0,"Invalid bootstrap")
    rng=np.random.default_rng(seed); results={k:[] for k in _values(y,p)}
    for _ in range(draws):
        i=rng.integers(0,len(y),len(y))
        a=_values(y[i],p[i])
        if other is not None:
            b=_values(y[i],other[i]); a={k:None if a[k] is None or b[k] is None else a[k]-b[k] for k in a}
        for k,v in a.items():
            if v is not None: results[k].append(v)
    return {k:{"low":float(np.percentile(v,2.5)) if v else None,"high":float(np.percentile(v,97.5)) if v else None,"valid_draws":len(v),"draws":draws} for k,v in results.items()}

def paired_permutation(y,p,q,draws=10000,seed=42):
    def score(a): return macro([corr(y[:,j],a[:,j]) for j in range(5)])
    s,t=score(p),score(q)
    if s is None or t is None: return {"p":None,"valid_draws":0}
    observed=s-t; rng=np.random.default_rng(seed); valid=extreme=0
    for _ in range(draws):
        swap=rng.random(len(y))<.5
        a,b=score(np.where(swap[:,None],q,p)),score(np.where(swap[:,None],p,q))
        if a is not None and b is not None:
            valid+=1; extreme+=abs(a-b)>=abs(observed)
    return {"difference":observed,"p":(extreme+1)/(valid+1),"valid_draws":valid}

def write_predictions(path,ids,split,method,run_id,p,runtimes=None):
    require(len(ids)==len(set(ids))==len(p),"Prediction ID mismatch")
    runtimes=[0.0]*len(ids) if runtimes is None else runtimes
    records=[]
    for uid,a,rt in zip(ids,p,runtimes):
        ok=np.isfinite(a)&(a>=0)&(a<=100)
        records.append({"user_id":uid,"split":split,"method":method,"run_id":run_id,"calibrated":"false","status":"ok" if ok.all() else "runtime_error","runtime_s":rt,**{t:float(v) if good else "" for t,v,good in zip(TRAITS,a,ok)}})
    path.parent.mkdir(parents=True,exist_ok=True); write_csv(path,PRED_FIELDS,records)

def read_predictions(path,ids,split):
    r=list(rows(path))
    require(len(r)==len(ids) and len(set(x["user_id"] for x in r))==len(ids) and set(ids)=={x["user_id"] for x in r},"Prediction cohort mismatch")
    require(all(set(x)==set(PRED_FIELDS) and x["split"]==split and x["status"] in STATUSES for x in r),"Prediction schema invalid")
    require(len({(x["method"],x["run_id"],x["calibrated"]) for x in r})==1,"Mixed prediction runs")
    index={x["user_id"]:x for x in r}; out=[]
    for uid in ids:
        x=index[uid]; a=[float(x[t]) if x[t] else np.nan for t in TRAITS]
        require(all(np.isnan(v) or np.isfinite(v) and 0<=v<=100 for v in a),"Out-of-range prediction")
        require(x["status"] not in ("ok","ok_repaired") or np.isfinite(a).all(),"Successful row missing score")
        out.append(a if x["status"] in ("ok","ok_repaired") else [np.nan]*5)
    return np.asarray(out)

def holm(ps):
    order=sorted((p,k) for k,p in ps.items() if p is not None)
    out={k:None for k in ps}; prev=0.0
    for i,(p,k) in enumerate(order):
        prev=max(prev,min(1,p*(len(order)-i))); out[k]=prev
    return out
