"""Train-only sklearn pipelines: validation selection, frozen config inference."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .evaluate import corr,macro,impute
from .util import *

def pipeline(alpha):
    return make_pipeline(StandardScaler(),Ridge(alpha=float(alpha),fit_intercept=True))

def fit_predict(x,y,v,alpha,clip=True):
    good=np.isfinite(x).all(axis=1)
    valid=np.isfinite(v).all(axis=1)
    require(good.sum()>=2,"Insufficient complete training features")
    model=pipeline(alpha)
    model.fit(x[good].astype(np.float64),y[good].astype(np.float64)/100.0)
    p=np.full((len(v),y.shape[1]),np.nan)
    if valid.any(): p[valid]=model.predict(v[valid].astype(np.float64))*100
    return np.clip(p,0,100) if clip else p

def select(train,y,val,z,alphas,layers=LAYERS,clip=True):
    require(train.ndim==val.ndim==3 and train.shape[1:]==val.shape[1:] and len(layers)==train.shape[1] and y.shape==(len(train),5) and z.shape==(len(val),5),"Probe input shape mismatch")
    mean=y.mean(axis=0); table=[]; best={}; predictions={}
    for k,layer in enumerate(layers):
        for alpha in alphas:
            raw=fit_predict(train[:,k,:],y,val[:,k,:],alpha,clip)
            pred,_=impute(raw,mean)
            for j,t in enumerate(TRAITS):
                r=corr(z[:,j],pred[:,j])
                table.append({"layer":layer,"trait":t,"alpha":float(alpha),"pearson":r})
                key=(layer,t)
                candidate=(float("-inf") if r is None else r,float(alpha))
                if key not in best or candidate>best[key][0]:
                    best[key]=(candidate,{"layer":layer,"alpha":float(alpha),"pearson":r,"grid_edge":alpha in (min(alphas),max(alphas))})
                    predictions[key]=raw[:,j]
    by_layer={str(layer):{t:best[(layer,t)][1] for t in TRAITS} for layer in layers}
    def best_for(t,choices):
        return max((best[(l,t)][1] for l in choices),key=lambda b:(float("-inf") if b["pearson"] is None else b["pearson"],b["alpha"],-b["layer"]))
    per={t:best_for(t,layers) for t in TRAITS}
    inter={t:best_for(t,[l for l in layers if l!=36] or layers) for t in TRAITS}
    layer_macro={l:macro([by_layer[str(l)][t]["pearson"] for t in TRAITS]) for l in layers}
    single=max(layers,key=lambda l:(float("-inf") if layer_macro[l] is None else layer_macro[l],-l))
    choices={"selected_per_trait":per,"selected_intermediate":inter,"selected_single":by_layer[str(single)],"final":by_layer[str(layers[-1])]}
    out={name:np.column_stack([predictions[(s[t]["layer"],t)] for t in TRAITS]) for name,s in choices.items()}
    layer_predictions={str(l):np.column_stack([predictions[(l,t)] for t in TRAITS]) for l in layers}
    return {"grid":table,"by_layer":by_layer,"choices":choices,"layer_macro":layer_macro},out,layer_predictions

def locked_predict(train,y,other,selection,layers=LAYERS,clip=True):
    out={}
    for name,spec in selection.items():
        cols=[]
        for j,t in enumerate(TRAITS):
            item=spec[t]; k=layers.index(item["layer"])
            cols.append(fit_predict(train[:,k,:],y[:,j:j+1],other[:,k,:],item["alpha"],clip)[:,0])
        out[name]=np.column_stack(cols)
    return out
