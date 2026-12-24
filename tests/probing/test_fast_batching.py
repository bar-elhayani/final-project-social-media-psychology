"""Synthetic cross-author batching and OOM fallback; no model or real corpus."""
from types import SimpleNamespace as NS
import numpy as np
from src.probing.extract import FrozenQwen

class FakeOOM(Exception): pass

def synthetic_model(max_batches=99):
    model=FrozenQwen.__new__(FrozenQwen)
    model.cfg={"chunk_tokens":5,"batch_size":8,"author_batch_size":8}
    model.torch=NS(cuda=NS(is_available=lambda:False,empty_cache=lambda:None,OutOfMemoryError=FakeOOM))
    model.tokenize=lambda x:list(x)
    calls=[]
    def forward(batch):
        calls.append(len(batch))
        if len(batch)>max_batches: raise FakeOOM()
        a=np.stack([np.full((6,3),np.mean(c),dtype=np.float32) for c in batch])
        return a,np.array([len(c) for c in batch])
    model.forward=forward
    return model,calls

def test_multi_author_exact_weights_and_independent_aggregation():
    model,calls=synthetic_model()
    users=[list(range(1,14)),[99,98,97],list(range(30,48)),[9]]
    expected=[model.extract(x)[0] for x in users]
    calls.clear()
    grouped=model.extract_many(users)
    assert len(calls)<len(users)
    for x,(a,t),ref in zip(users,grouped,expected):
        np.testing.assert_allclose(a,ref,atol=1e-6)
        assert t["tokens"]==len(x) and t["token_coverage"]==1.0
        assert t["authors_in_batch"]==len(users)

def test_multi_author_oom_fallback_preserves_order_and_coverage():
    model,calls=synthetic_model(max_batches=2)
    users=[list(range(1,12)),[88,11,12],list(range(50,69))]
    result=model.extract_many(users)
    assert max(calls)>2 and len(result)==3
    for user,(a,t) in zip(users,result):
        np.testing.assert_allclose(a,np.mean(user),atol=1e-5)
        assert t["oom_retries"]>0 and t["batch_size"]<=2 and t["tokens"]==len(user)
