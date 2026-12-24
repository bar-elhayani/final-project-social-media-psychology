import unittest, tempfile, contextlib, io, json
from pathlib import Path
from common import *
from pipeline import profile
from experiment import execute
from test_system import Fake, fixture, R


class Smoke25856178(unittest.TestCase):
    def test_worst_case_profile_fits_limit(self):
        # Ten records split 5/5 in one trait give 25 pairs to copy. About 2.5 chars per token observed.
        x={t:[] for t in T}
        x['C']=[dict(ref='e'+str(i),observation='x'*120) for i in range(1,11)]
        x['contradictions']=[dict(trait='C',segments=['s01_01','s02_01'])]*25
        x['not_observable']=list('OEAN')
        self.assertLess(len(json.dumps(x))/2.3,CFG['limits']['P'])

    def test_missing_refs_rejected(self):
        ev=dict(evidence={'e1':R,'e2':R})
        x={t:[] for t in T}
        x['C']=[dict(ref='e1',observation='plans work')]
        self.assertRaises(ValueError,profile,x,ev)

    def test_profile_repair_lists_ids(self):
        class Skips(Fake):
            def __call__(self,messages,limit):
                out=super().__call__(messages,limit)
                if limit==CFG['limits']['P'] and 'Profile repair' not in messages[0]['content']:
                    x=json.loads(out['raw'])
                    x['C']=[]
                    out['raw']=json.dumps(x)
                return out
        backend=Skips()
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            _,summary=execute(fixture(1),Path(d),backend,'v1','cfg','train')
        for m in ('C3','C4','C5'):
            self.assertEqual(summary['conditions'][m]['coverage'],1)
        self.assertTrue(any('{"O": [], "C": ["e1"]' in m[0]['content'] for m in backend.messages))
