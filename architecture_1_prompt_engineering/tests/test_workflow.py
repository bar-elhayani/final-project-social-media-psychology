"""Exercise CLI gates with simulated GPU, OS lock and model output."""
from test_system import *
del Test
from unittest.mock import MagicMock
import run

class Lifecycle(unittest.TestCase):
    def test_gates(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            root=Path(d)
            sig=create(root/'benchmark',44)
            base=root/'runs'/sig
            gpu=Fake()
            def phase(*args):
                with patch.object(sys,'argv',['run.py',*args]):
                    run.main()
            def simulated(users,out,backend,version,config,split):
                self.assertEqual(len(users),{'train':5 if out.name=='smoke' else 30,'validation':7,'test':7}[split])
                v={k:dict.fromkeys(T,i) for i,k in enumerate(users)}
                return {f'C{i}':v for i in range(1,6)},dict(quote_rate=1,peak_vram=1,mean_s=1,
                    total_s=1,stages={k:dict(seconds=1) for k in 'EPDQ'},
                    conditions={k:dict(coverage=1,standalone_s=1,incremental_s=1) for k in v_methods})
            v_methods=['C1','C2','C3','C4','C5']
            def quick(*args):
                return evaluate(*args[:-1],B=5)
            with (patch.dict(os.environ,A1_PRIVATE=d,A1_MANIFEST=str(root/'benchmark'),A1_DIGEST=sig,A1_POLICY='mean',A1_CONTRACT_REVIEWED='yes'),
                patch.dict(sys.modules,{'fcntl':MagicMock(),'resource':MagicMock()}),
                patch.object(run,'identity',return_value={}),patch.object(run,'diagnostics',return_value={}),
                patch.object(run,'GPU',return_value=gpu),patch.object(run,'execute',side_effect=simulated),
                patch.object(run,'evaluate',side_effect=quick),patch.object(os,'umask'),patch.object(run,'audit',return_value=0)):
                import resource
                resource.getrusage.return_value.ru_maxrss=100
                phase('check')
                phase('smoke')
                self.assertEqual(gpu.calls,20)
                self.assertRaises(ValueError,phase,'validation')
                phase('pilot')
                self.assertRaises(ValueError,phase,'test','--approved')
                for v in candidates(CFG['stage_versions']):
                    phase('validation','--approved','--version',v)
                phase('freeze','--approved')
                self.assertRaises(ValueError,phase,'validation','--approved')
                phase('test','--approved','--team-locked')
                first=read(base/'test'/'complete.json')
                phase('test','--approved','--team-locked')
                self.assertEqual(read(base/'test'/'complete.json'),first)
                self.assertTrue(first['passed'])
