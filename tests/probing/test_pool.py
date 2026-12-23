import numpy as np
import pytest
from src.probing.pool import *
from src.probing.util import ContractError,LAYERS

def test_masked_hand_calculation():
    h=np.array([[[1,2],[3,4],[200,200]],[[5,6],[100,100],[100,100]]],dtype=np.float32)
    p,w=masked_mean(h,[[1,1,0],[1,0,0]])
    np.testing.assert_array_equal(p,[[2,3],[5,6]])
    np.testing.assert_allclose(aggregate(p,w),[3,4])
    assert p.dtype==np.float32

def test_pad_invariance():
    x=np.arange(12).reshape(1,3,4)
    a,_=masked_mean(x,[[1,1,1]])
    b,_=masked_mean(np.pad(x,((0,0),(0,4),(0,0)),constant_values=100),[[1,1,1,0,0,0,0]])
    np.testing.assert_array_equal(a,b)

def test_chunk_coverage_and_shape():
    a=list(range(1031)); seq=chunks(a,512)
    assert list(map(len,seq))==[512,512,7]
    x,m=pad(seq,0)
    assert m.sum()==len(a) and x.shape==(3,512)
    assert LAYERS==(1,9,18,27,35,36)

def test_zero_mask():
    with pytest.raises(ContractError):masked_mean(np.zeros((1,2,3)),[[0,0]])

def test_empty():
    with pytest.raises(ContractError):chunks([],512)

def test_fake_hidden_states_batch_invariance():
    seq=[[1,2,3],[4],[5,6]]
    ids,mask=pad(seq,0)
    hidden=np.stack([ids,ids*2],axis=-1).astype(np.float32)
    combined,w=masked_mean(hidden,mask)
    individual=[masked_mean(np.stack([c,np.array(c)*2],axis=-1)[None,:,:],np.ones((1,len(c))))[0][0] for c in seq]
    np.testing.assert_array_equal(combined,individual)
