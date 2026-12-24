"""Software integration: no research outputs or real inputs."""
import numpy as np
from src.probing.manifest import Manifest
from src.probing.store import Store
from src.probing.probe import select
from src.probing.evaluate import evaluate,write_predictions,read_predictions
from src.probing.__main__ import main

def test_full_fixture_pipeline(manifest_fixture,tmp_path):
    m=Manifest(manifest_fixture,fixture=True)
    mt,_,y=m.load("train"); mv,_,z=m.load("validation")
    s=Store(tmp_path/"fixture_store",m.fingerprint,{"fixture":True},(6,4))
    rng=np.random.default_rng(42)
    for r in mt+mv: s.put(r,rng.normal(size=(6,4)).astype(np.float32),{"token_coverage":1.0})
    train,_,_=s.assemble(mt); val,_,_=s.assemble(mv)
    _,p,_=select(train,y,val,z,[1,10])
    ids=[r["user_id"] for r in mv]
    path=tmp_path/"TEST_ONLY.csv"
    write_predictions(path,ids,"validation","TEST_ONLY","TEST_ONLY",p["selected_per_trait"])
    result=evaluate(z,read_predictions(path,ids,"validation"),y.mean(axis=0))
    assert result["coverage"]["authors"]==len(mv)
def test_default_and_blocked_commands(tmp_path):
    assert main(["prepare","--state",str(tmp_path/"readiness.json")])==0
    assert main(["run"])==2
    assert main(["heldout"])==2
    assert main(["extract","--split","validation"])==2
