import numpy as np
import pytest
from src.probing.baseline import load_embeddings
from src.probing.util import *

def test_gte_embedding_adapter(tmp_path):
    f=tmp_path/"fixture.npz"
    np.savez(f,features=np.array([[1,2],[3,4]]),user_ids=np.array(["b","a"]))
    atomic_json(f.with_suffix(".run.json"),{"manifest_sha256":"fixture","split":"train","file_sha256":file_hash(f),"method":"GTE","model_id":"fixture","model_revision":"fixture"})
    a,_=load_embeddings(f,["a","b"],"fixture","train")
    np.testing.assert_array_equal(a,[[3,4],[1,2]])
    with pytest.raises(ContractError):load_embeddings(f,["a","c"],"fixture","train")
