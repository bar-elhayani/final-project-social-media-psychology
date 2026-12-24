import numpy as np
import pytest
from src.probing.store import Store
from src.probing.util import ContractError

def row(i=1):
    return {"user_id":f"{i:016x}","split":"train","text_sha256":"a"*64}
def test_store_resume(tmp_path):
    s=Store(tmp_path,"m",{"revision":"1"},(6,4)); r=row()
    a=np.ones((6,4),dtype=np.float32)
    assert s.get(r) is None
    s.put(r,a,{"token_coverage":1.0})
    np.testing.assert_array_equal(s.get(r)[0],a)
    s.path(r).write_bytes(b"partial")
    assert s.get(r) is None
    s.put(r,a,{"token_coverage":1.0})
    assert s.get(r) is not None
def test_invalidation(tmp_path):
    s=Store(tmp_path,"m",{"revision":"1"},(6,4)); r=row()
    s.put(r,np.ones((6,4),dtype=np.float32),{"token_coverage":1.0})
    assert s.get({**r,"text_sha256":"b"*64}) is None
    assert Store(tmp_path,"m",{"revision":"2"},(6,4)).get(r) is None
    assert Store(tmp_path,"another",{"revision":"1"},(6,4)).get(r) is None
def test_order_partial_concurrent(tmp_path):
    s=Store(tmp_path,"m",{},(6,4)); t=Store(tmp_path,"m",{},(6,4))
    for i,store in [(2,s),(1,t)]:store.put(row(i),np.full((6,4),i,dtype=np.float32),{"token_coverage":1.0})
    a,missing,_=s.assemble([row(1),row(2),row(3)],True)
    assert a[0,0,0]==1 and a[1,0,0]==2 and missing==[2] and np.isnan(a[2]).all()
    with pytest.raises(ContractError):s.assemble([row(1),row(3)])
    with pytest.raises(ContractError):s.assemble([row(1),row(1)])
def test_bad_shape_dtype(tmp_path):
    s=Store(tmp_path,"m",{},(6,4))
    with pytest.raises(ContractError):s.put(row(),np.zeros((6,4),dtype=np.float64),{"token_coverage":1})


def test_explicit_locked_store_identity(tmp_path):
    r=row(); a=np.ones((6,4),dtype=np.float32)
    old=Store(tmp_path,"m",{},(6,4),code_identity="a"*64)
    old.put(r,a,{"token_coverage":1.0})
    assert Store(tmp_path,"m",{},(6,4)).get(r) is None
    np.testing.assert_array_equal(Store(tmp_path,"m",{},(6,4),code_identity="a"*64).get(r)[0],a)
