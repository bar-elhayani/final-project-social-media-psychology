import unittest, json, tempfile
from pathlib import Path
from test_system import Fake, fixture
from common import read, parse, score, T
from pipeline import profile
from experiment import execute, Session, Invalid
from q_audit import canonical

class Audit(unittest.TestCase):
    def test_forms(self):
        rows=[[40,3,'none'],[26,4,'supported']]
        objects=[dict(item_id=i,answer=a,basis=b) for i,a,b in rows]
        for v in (rows,objects,dict(items=objects),dict(source={},items=rows)):
            self.assertEqual(canonical(v,[40,26],False,{}),rows)
        with self.assertRaises(ValueError):
            parse('{"items":[],"items":[]}')
    def test_invalid(self):
        for a in ([[1,1,'none'],[1,3,'none']], [[1,3,'none']],[[1,1,'none'],[9,2,'supported']],
                  dict(source={},items=[[1,'text'],[2,'text']]),
                  *([[1,3,'none'],[2,v,b]] for v,b in [(6,'none'),(0,'none'),(True,'none'),
                       (2.0,'none'),('2','none'),(2,'unknown')])):
            with self.assertRaises(ValueError):
                canonical(a,[1,2],True,{})
    def test_deltas(self):
        for i in range(1,51):
            raw=[[j,1 if i==j else 3,'supported'] for j in range(1,51)]
            before=score(raw)[0]
            raw[i-1][2]='none'
            e={}
            after=score(canonical(raw,list(range(1,51)),True,e))[0]
            edit=e['changes'][0]
            t=edit['trait']
            self.assertEqual(after[t]-before[t],edit['delta_points'])
            self.assertEqual(raw[i-1][1],1)
    def test_profile_retry(self):
        ev={'evidence':{'e4':{'trait':'A'}}}
        p={t:[] for t in T}
        p['A']=[dict(ref='e4',observation='helps'),dict(ref='e4',observation='shares')]
        with self.assertRaises(ValueError):
            profile(p,ev)
        with tempfile.TemporaryDirectory() as d:
            def backend(msg,n):
                return dict(raw=json.dumps(p))
            s=Session(backend,Path(d),'v1','test','sample')
            with self.assertRaises(Invalid):
                s('P','ablation',ev,lambda v:profile(v,ev),None)
            self.assertEqual(len(s.events),2)
    def test_c4(self):
        fake=Fake()
        def backend(msg,n):
            event=fake(msg,n)
            data=parse(msg[1]['content'])
            if 'not_observable' in data.get('source',{}):
                rows=parse(event['raw'])
                for row in rows:
                    row[1]={50:1,17:1,30:2}.get(row[0],3)
                event['raw']=json.dumps(rows)
            return event
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            _,s=execute(fixture(1),path,backend,'v1','check','train')
            for k,r in s['conditions'].items():
                self.assertEqual(r['strict_coverage'],int(k!='C4'))
                self.assertEqual(r['coverage'],1)
                self.assertEqual(r['corrected_items'],3 if k=='C4' else 0)
            self.assertEqual(s['conditions']['C4']['statuses'],{'ok_protocol_corrected':1})
            self.assertTrue(any('[50, 1, "none"]' in read(f)['raw'] for f in (path/'calls').glob('*.json')))
            self.assertEqual(execute(fixture(1),path,backend,'v1','check','train')[1],s)
    def test_retry_success(self):
        for bad in ([[50,1,'none']],dict(items=[[50,'statement']],source={})):
            with tempfile.TemporaryDirectory() as d:
                responses=iter([bad,[[50,4,'supported']]])
                s=Session(lambda *a:dict(raw=json.dumps(next(responses))),Path(d),'v1','c','u')
                self.assertEqual(s('Q','regular',dict(items=[[50,'statement']]),lambda x:x,None),[[50,4,'supported']])
                self.assertEqual(len(s.events),2)
    def test_private_error(self):
        def fail(*a):
            raise RuntimeError('CUDA error secret-text')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            _,s=execute(fixture(1),path,fail,'v1','check','train')
            self.assertIn('cuda',s['errors'])
            for f in (path/'calls').glob('*.json'):
                self.assertNotIn('secret-text',f.read_text())
                self.assertTrue(read(f)['frames'])
