"""Paired user resampling. Constant columns remain undefined."""
import warnings
import numpy as np
from scipy.stats import rankdata
from common import *

PAIRS=[('C2','C1'),('C3','C1'),('C4','C1'),('C4','C2'),('C4','C3'),('C4','C5')]
def corr(a,b):
    a=a-a.mean(1,keepdims=True)
    b=b-b.mean(1,keepdims=True)
    den=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    return np.divide((a*b).sum(1),den,out=np.full_like(den,np.nan),where=den>0)

def metrics(y,x,valid):
    with warnings.catch_warnings(),np.errstate(all='ignore'):
        warnings.simplefilter('ignore',RuntimeWarning)
        a=np.where(np.isfinite(x),y,np.nan)
        def center(v):
            return v-np.nanmean(v,axis=1,keepdims=True)
        def r(u,v):
            result=corr(np.nan_to_num(center(u)),np.nan_to_num(center(v)))
            return np.where((np.nanmax(u,1)>np.nanmin(u,1)) & (np.nanmax(v,1)>np.nanmin(v,1)),result,np.nan)
        def rank(z):
            return rankdata(z,axis=1,nan_policy='omit')
        err=x-a
        sd=np.nanstd(a,1)
        d=dict(pearson=r(a,x),spearman=r(rank(a),rank(x)),mae=np.nanmean(abs(err),1),
               rmse=np.sqrt(np.nanmean(err**2,1)),coverage=valid.mean(1),truth_mean=np.nanmean(a,1),
               truth_sd=sd,pred_mean=np.nanmean(x,1),pred_sd=np.nanstd(x,1),
               compression=np.nanstd(x,1)/np.where(sd>0,sd,np.nan))
        for k,v in d.items():
            d[k]=np.column_stack([v,v.mean(1)])
        return d

def finite(x):
    return float(x) if np.isfinite(x) else None

def interval(v):
    ok=v[1:][np.isfinite(v[1:])]
    bounds=np.percentile(ok,[2.5,97.5]) if len(ok) and np.isfinite(v[0]) else [None,None]
    return dict(value=finite(v[0]),lower=bounds[0],upper=bounds[1],defined_draws=len(ok))

def matrix(ids,records):
    check(set(ids)==set(records),'missing rows')
    return np.array([[records[i][t] if records[i][t] not in ('',None) else np.nan for t in T] for i in ids],float)

def evaluate(labels,train,preds,out,policy,B=2000):
    check(policy in ['mean','paired_complete'])
    ids=list(labels)
    y=matrix(ids,labels)
    mu=matrix(list(train),train).mean(0)
    check(np.isfinite(mu).all() and np.isfinite(y).all())
    X={m:matrix(ids,p) for m,p in preds.items()}
    X['mean']=np.broadcast_to(mu,y.shape)
    check(all(np.all(np.isnan(x)|((x>=0)&(x<=100))) for x in X.values()))
    valid={m:np.isfinite(x) for m,x in X.items()}
    save(out/'bins.json',{m:{t:np.histogram2d(y[:,j],x[:,j],bins=20,range=((0,100),(0,100)))[0].tolist()
         for j,t in enumerate(T)} for m,x in X.items()})
    mask=np.logical_and.reduce(list(valid.values())).all(1)
    save(out/'mean.csv',[dict(user_id=u,**dict(zip(T,mu))) for u in ids])
    save(out/'missing.json',{m:{t:int(n) for t,n in zip(T,(~v).sum(0))} for m,v in valid.items()})
    rng=np.random.default_rng(42)
    draws=np.vstack([np.arange(len(y)),rng.integers(len(y),size=(B,len(y)))])
    rows,delta=[],[]
    for mode in ('mean','paired_complete'):
        arrays={}
        for m,x in X.items():
            z=np.where(valid[m],x,mu) if mode=='mean' else np.where(mask[:,None],x,np.nan)
            if mode=='mean' and not valid[m].all():
                save(out/f'{m}_imputed.csv',[dict(user_id=u,**dict(zip(T,v))) for u,v in zip(ids,z)])
            batches=[metrics(y[i],z[i],valid[m][i]) for i in np.array_split(draws,1+B//100)]
            arrays[m]={k:np.vstack([a[k] for a in batches]) for k in batches[0]}
            for key,stats in arrays[m].items():
                for j,t in enumerate([*T,'macro']):
                    rows.append(dict(policy=mode,method=m,metric=key,trait=t,
                                     n=len(ids) if mode=='mean' else int(mask.sum()),**interval(stats[:,j])))
        for a,b in PAIRS+[('interaction','2x2')]:
            for k in ('pearson','mae'):
                def v(m):
                    return arrays[m][k][:,-1]
                diff=v(a)-v(b) if a!='interaction' else (v('C4')-v('C3'))-(v('C2')-v('C1'))
                delta.append(dict(policy=mode,contrast=a+'-'+b,metric=k,**interval(diff)))
    save(out/'metrics.csv',rows)
    save(out/'paired.csv',delta)
    return {r['method']:r['value'] for r in rows if r['trait']=='macro' and r['metric']=='pearson' and r['policy']==policy}
