from test_system import *
del Test

class Diagnostics(unittest.TestCase):
    def test_uncached(self):
        backend=Fake()
        for _ in range(2):
            report=stability(backend,['I plan my work every week.'])
            self.assertTrue(report['stable'])
        self.assertEqual(len({digest(x) for x in backend.messages}),1)
        self.assertEqual(backend.calls,40)
    def test_sensitivity(self):
        from sensitivity import wording
        self.assertEqual(len(candidates(dict.fromkeys('EPDQ',3))),9)
        self.assertRaises(ValueError,candidates,dict.fromkeys('EPDQ',4))
        for v in candidates(CFG['stage_versions'])[1:]:
            self.assertEqual([s for s in 'EPDQ' if wording(v,s)!='v1'],[v[0]])
        with tempfile.TemporaryDirectory() as d:
            for v in candidates(CFG['stage_versions']):
                save(Path(d)/('validation-'+v)/'complete.json',dict(signature='x',passed=True,
                    macro={'C4':.25 if v=='Q2' else .21,'C3':.6 if v=='D2' else .1}))
            self.assertEqual(selection(Path(d),'x')[0],'Q2')
            self.assertRaises(ValueError,selection,Path(d),'wrong')
    def test_reuse(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            base=Path(d)
            fake=Fake()
            execute(fixture(1),base/'validation-v1',fake,'v1',digest(['x','v1']),'validation')
            save(base/'validation-v1'/'complete.json',dict(signature='x'))
            execute(fixture(1),base/'validation-D2',fake,'D2',digest(['x','D2']),'validation')
            self.assertEqual(fake.calls,23)
    def test_oom(self):
        def oom(*args):
            raise RuntimeError('OOM')
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p,s=execute(fixture(1),Path(d),oom,'v1','x','train')
            self.assertFalse(passed(s))
            self.assertEqual(s['conditions']['C1']['statuses'],{'runtime_error':1})
    def test_sealed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            approved=create(root)
            rows=[parse(line) for line in (root/'users.jsonl').read_text().splitlines()]
            rows[-1]['targets']['E']='invalid'
            save(root/'users.jsonl',''.join(json.dumps(r)+'\n' for r in rows))
            # The shared loader validates the complete approved release before any split is exposed.
            self.assertRaises(ValueError,Benchmark,root,approved)
            self.assertRaises(ValueError,Benchmark,root,seal(root))
