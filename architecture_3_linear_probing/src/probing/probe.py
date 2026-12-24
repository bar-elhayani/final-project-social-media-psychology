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
    if valid.any():
        prediction=np.asarray(model.predict(v[valid].astype(np.float64)))
        # sklearn versions may squeeze a one-target regression to shape (n,).
        if prediction.ndim==1 and y.shape[1]==1:
            prediction=prediction[:,None]
        require(prediction.shape==(int(valid.sum()),y.shape[1]),"Unexpected Ridge prediction shape")
        p[valid]=prediction*100
    return np.clip(p,0,100) if clip else p

class PreparedRidge:
    """Reusable train-only dual Ridge factorization for the shuffle null.

    StandardScaler and the centered Gram matrix depend only on the features,
    not on the shuffled labels or alpha. Factoring each layer once preserves
    the same multi-output Ridge objective/intercept while avoiding 7,800
    redundant scaler/linear-system fits. Real primary fitting remains sklearn.
    """
    def __init__(self,x,v):
        self.good=np.isfinite(x).all(axis=1)
        self.valid=np.isfinite(v).all(axis=1)
        require(self.good.sum()>=2,"Insufficient complete training features")
        scaler=StandardScaler()
        a=scaler.fit_transform(x[self.good].astype(np.float64))
        center=a.mean(axis=0); a-=center
        gram=a@a.T
        self.eigenvalues,self.eigenvectors=np.linalg.eigh(gram)
        if self.valid.any():
            b=scaler.transform(v[self.valid].astype(np.float64))-center
            self.cross=(b@a.T)@self.eigenvectors
        else:
            self.cross=np.empty((0,len(a)),dtype=np.float64)

    def predictions(self,y,alphas,clip=True):
        target=y[self.good].astype(np.float64)/100.0
        offset=target.mean(axis=0)
        projected=self.eigenvectors.T@(target-offset)
        for alpha in alphas:
            require(np.isfinite(alpha) and alpha>0,"Prepared Ridge requires positive alpha")
            p=np.full((len(self.valid),y.shape[1]),np.nan)
            if self.valid.any():
                p[self.valid]=(self.cross@(projected/(self.eigenvalues+float(alpha))[:,None])+offset)*100
                # Make truly constant target columns exactly constant; avoid
                # floating noise causing a spurious Pearson for an undefined fit.
                constant=np.ptp(target,axis=0)==0
                p[np.ix_(self.valid,constant)]=target[0,constant]*100
            yield np.clip(p,0,100) if clip else p

def prepare_ridge_grid(train,val):
    require(train.ndim==val.ndim==3 and train.shape[1:]==val.shape[1:],"Probe input shape mismatch")
    return [PreparedRidge(train[:,k,:],val[:,k,:]) for k in range(train.shape[1])]

def select(train,y,val,z,alphas,layers=LAYERS,clip=True,*,prepared=None):
    require(train.ndim==val.ndim==3 and train.shape[1:]==val.shape[1:] and len(layers)==train.shape[1] and y.shape==(len(train),5) and z.shape==(len(val),5),"Probe input shape mismatch")
    require(prepared is None or len(prepared)==len(layers),"Prepared Ridge layer mismatch")
    mean=y.mean(axis=0); table=[]; best={}; predictions={}
    for k,layer in enumerate(layers):
        raw_grid=(fit_predict(train[:,k,:],y,val[:,k,:],alpha,clip) for alpha in alphas) if prepared is None else prepared[k].predictions(y,alphas,clip)
        for alpha,raw in zip(alphas,raw_grid):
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
