import os, sys, tempfile, unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace as NS
from pathlib import Path
from test_system import Fake,fixture
from experiment import execute
from bar_data import Shared
from common import T

class Cluster(unittest.TestCase):
    def test_contract(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'src/benchmark/contract.py'
            path.parent.mkdir(parents=True)
            path.touch()
            man=NS(content_hash='a'*64,header=dict(manifest_version='1',targets=dict(order=list(T),score_min=0,score_max=100)),
                   split_records=lambda s:[NS(user_key=s,segments=['second','first'],targets=(1,2,3,4,5))])
            load=Mock(return_value=man)
            mod=NS(__file__=str(path),load_manifest=load)
            with patch.dict(sys.modules,{'src.benchmark':NS(contract=mod)}),patch.object(sys,'path',sys.path.copy()),patch.dict(os.environ,BAR_REPO=d,ARCH2_MANIFEST_DIR=d,ARCH2_MANIFEST_HASH='a'*64):
                db=Shared()
                load.assert_called_once_with(Path(d),expected_hash='a'*64,require_approved=True)
                self.assertEqual(db.texts(['train']),{'train':['second','first']})
                self.assertEqual(db.labels('validation')['validation']['N'],5)
                man.content_hash='z'
                self.assertRaises(ValueError,Shared)

    def test_batch(self):
        class Backend(Fake):
            peak=0
            def batch(self,requests):
                self.peak=max(self.peak,len(requests))
                if len(requests)>2:
                    raise RuntimeError('OOM')
                return [self(*req) for req in requests]
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,A1_BATCH='4'):
            backend=Backend()
            a,s=execute(fixture(5),Path(d)/'a',backend,'v1','x','train')
            b,_=execute(fixture(5),Path(d)/'b',Fake(),'v1','x','train')
            self.assertGreater(backend.peak,1)
            self.assertTrue(all(v['coverage']==1 for v in s['conditions'].values()))
            for m in a:
                for k in a[m]:
                    for t in T:
                        self.assertEqual(a[m][k][t],b[m][k][t])
