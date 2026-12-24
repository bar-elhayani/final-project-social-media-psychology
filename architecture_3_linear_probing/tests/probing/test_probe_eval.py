import numpy as np
import pytest
from src.probing.probe import *
from src.probing.evaluate import *
from src.probing.controls import *

def sample():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(80,6,4)).astype(np.float32)
    y=np.clip(50+10*x[:,0,:1]*np.arange(1,6),0,100)
    return x[:60],y[:60],x[60:],y[60:]

def test_planted_linear_and_locked_predict():
    x,y,v,z=sample()
    s,p,_=select(x,y,v,z,[1,10])
    assert all(i["layer"]==1 for i in s["choices"]["selected_per_trait"].values())
    q=locked_predict(x,y,v,s["choices"])
    np.testing.assert_allclose(p["selected_per_trait"],q["selected_per_trait"],atol=1e-5)
    assert metrics(z,p["selected_per_trait"])["macro"]["pearson"]>.8

def test_train_only_scaler():
    x,y,v,z=sample()
    m=pipeline(1);m.fit(x[:,0],y/100)
    np.testing.assert_allclose(m[0].mean_,x[:,0].mean(axis=0),atol=1e-6)
    assert not np.allclose(m[0].mean_,np.concatenate([x[:,0],v[:,0]+1000]).mean(axis=0))

def test_constant_and_ties():
    x,y,v,z=sample(); y[:]=50
    s,_,_=select(x,y,v,z,[1,10])
    assert s["choices"]["selected_per_trait"]["O"]["pearson"] is None
    assert s["choices"]["selected_per_trait"]["O"]["alpha"]==10
    assert s["choices"]["selected_per_trait"]["O"]["layer"]==1

def test_controls():
    x,y,v,z=sample()
    a=shuffled(y,42); np.testing.assert_array_equal(a,shuffled(y,42))
    assert sorted(map(tuple,a))==sorted(map(tuple,y))
    b=shuffle_control(x,y,v,z,[1,10],runs=2)
    assert b==shuffle_control(x,y,v,z,[1,10],runs=2)
    assert gaussian_features(x.shape,42).shape==x.shape
    c=precision_cosine(x,x)
    np.testing.assert_allclose(c["per_layer_mean"],np.ones(6),atol=1e-5)

@pytest.mark.parametrize("n,d",[(29,71),(51,7)])
def test_cached_ridge_matches_sklearn_with_missing_rows_and_constant_labels(n,d):
    rng=np.random.default_rng(123)
    x=rng.normal(size=(n,d)); v=rng.normal(size=(13,d))
    x[:,0]=1; v[:,0]=7; x[1,1]=np.nan; v[2,1]=np.nan
    y=rng.uniform(0,100,size=(n,5)); y[:,4]=42
    alphas=np.logspace(0,6,13)
    cache=PreparedRidge(x,v)
    for seed in (42,43,44):
        ys=shuffled(y,seed)
        for alpha,actual in zip(alphas,cache.predictions(ys,alphas)):
            expected=fit_predict(x,ys,v,alpha)
            np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=1e-8,equal_nan=True)

def test_cached_shuffle_selection_matches_original_grid():
    rng=np.random.default_rng(71)
    x=rng.normal(size=(35,6,53)); v=rng.normal(size=(12,6,53))
    y=rng.uniform(0,100,size=(35,5)); z=rng.uniform(0,100,size=(12,5))
    alphas=np.logspace(0,6,13); cached=prepare_ridge_grid(x,v)
    for seed in (42,43):
        ys=shuffled(y,seed)
        ref,p,_=select(x,ys,v,z,alphas)
        fast,q,_=select(x,ys,v,z,alphas,prepared=cached)
        for name in p:
            np.testing.assert_allclose(p[name],q[name],rtol=1e-7,atol=1e-7)
            for trait in TRAITS:
                assert ref["choices"][name][trait]["layer"]==fast["choices"][name][trait]["layer"]
                assert ref["choices"][name][trait]["alpha"]==fast["choices"][name][trait]["alpha"]

def test_known_metrics():
    y=np.tile(np.arange(4)[:,None],(1,5)).astype(float)
    p=y+2
    m=metrics(y,p)
    assert m["macro"]["pearson"]==pytest.approx(1)
    assert m["macro"]["mae"]==2 and m["macro"]["rmse"]==2
    assert metrics(y,np.ones_like(y))["macro"]["pearson"] is None
def test_failure_coverage_and_bootstrap():
    x,y,v,z=sample(); p=z.copy(); p[0]=np.nan
    a=evaluate(z,p,y.mean(axis=0)); assert a["coverage"]["complete"]==len(z)-1
    q,_=impute(p,y.mean(axis=0))
    assert intervals(z,q,10)==intervals(z,q,10)
    b=intervals(z,q,10,other=q)
    assert b["macro.mae"]["low"]==0 and b["macro.pearson"]["high"]==0
def test_predictions_schema(tmp_path):
    p=np.array([[1,2,3,4,5],[np.nan]*5]); ids=["a","b"]
    file=tmp_path/"fixture.csv";write_predictions(file,ids,"validation","fixture","fixture",p)
    q=read_predictions(file,ids,"validation")
    np.testing.assert_allclose(q,p,equal_nan=True)
    with pytest.raises(ContractError):read_predictions(file,["a","c"],"validation")
