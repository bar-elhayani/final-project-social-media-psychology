import unittest, tempfile, contextlib, io
from unittest.mock import patch
from run import *
from common import *
from pipeline import evidence,profile,blocks,score,scores
import numpy as np

def fixture(n=40):
    return {f'{i:016x}':[f'I plan my work every weekend for project {i} task {j}' for j in range(91)] for i in range(n)}

def create(path,n=40):
    users=fixture(n)
    rows=[]
    for i,(uid,text) in enumerate(users.items()):
        rows.append(dict(user_id=uid,split='train' if i<int(.7*n) else 'validation' if i<int(.85*n) else 'test',
            n_words=sum(len(s.split()) for s in text),n_comments=len(text),label_type='score',
            text_sha256=hashlib.sha256('\n'.join(text).encode()).hexdigest()))
    save(path/'manifest.csv',rows)
    save(path/'labels.csv',[dict(user_id=u,**dict.fromkeys(T,i)) for i,u in enumerate(users)])
    save(path/'texts.jsonl',''.join(json.dumps(dict(user_id=u,comments=v))+'\n' for u,v in users.items()))
    a=dict(version='synthetic',traits=list(T),N='Neuroticism',scale=[0,100],sampling_seed=42,split_seed=42,excluded_subreddits=41)
    a.update(dict.fromkeys('english complete_comments order_preserved no_replacement leak_regex dedup_within dedup_across_before_sampling eligible_1000 exclude_description no_age_gender_filter'.split(),True))
    save(path/'audit.json',a)
    return seal(path)

def seal(path):
    from benchmark import FILES
    h={n:sha(path/n) for n in FILES}
    save(path/'checksums.json',h)
    return digest(h)

R=dict(segment='s01',quote='I plan my work',behavior='plans work weekly',trait='C',direction='high',strength='weak')
class Fake:
    def __init__(self):
        self.calls=0
        self.messages=[]
    def __call__(self,messages,limit):
        self.calls+=1
        self.messages.append(messages)
        s=messages[0]['content']
        data=parse(messages[1]['content'])
        if limit==1200:
            x=dict(evidence=[R])
            if 'not_observable' in s:
                x.update(contradictions=[],not_observable=list('OEAN'))
        elif limit==600:
            x={t:[] for t in T}
            x['C']=[dict(ref='e1',observation='plans work weekly')]
            if 'not_observable' in s:
                x.update(contradictions=[],not_observable=list('OEAN'))
        elif limit==200:
            x=[[i,3,'none'] for i,_ in data['items']]
        else:
            x=dict.fromkeys(T,50)
        return dict(raw=json.dumps(x),seconds=.001,input_tokens=1,output_tokens=1,vram=0,at_limit=False)

class Test(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)
    def test_key(self):
        self.assertEqual(digest(ITEMS),'e5583e1da164be58d264adcd60731a1235d942c7885bc27ae1f3727c381282fd')
        self.assertEqual(list(blocks()),list(blocks()))
        self.assertEqual(sorted(i for b in blocks() for i,_ in b),list(range(1,51)))
        for a,expected in [(1,[30,40,50,40,20]),(3,[50]*5),(5,[70,60,50,60,80])]:
            self.assertEqual(list(score([[i,a,'supported'] for i in range(1,51)])[0].values()),expected)
        for a in [1,5]:
            rows=[[i['id'],6-a if i['reverse'] else a,'supported'] for i in ITEMS]
            self.assertEqual(list(score(rows)[0].values()),[25*(a-1)]*4+[25*(5-a)])
    def test_invalid(self):
        good=[[i,3,'none'] for i in range(1,51)]
        for bad in [good[:-1],good[1:]+[good[-1]]]+[good[1:]+[[1,a,b]] for a,b in
                [(True,'supported'),(1.5,'supported'),(6,'supported'),(0,'supported'),(5,'none'),(3,'x')]]:
            self.assertRaises(ValueError,score,bad)
        for v in (101,-1,True,float('nan')):
            self.assertRaises(ValueError,scores,dict.fromkeys(T,v))
        for s in ('{"a":1,"a":2}','NaN'):
            self.assertRaises(ValueError,parse,s)
    def test_ground(self):
        seg={'s01':'I plan my work today','s02':'I forgot everything'}
        x=dict(evidence=[R,dict(R,quote='made up'),dict(R,segment='s02',quote='I forgot',direction='low')],
               contradictions=[],not_observable=[])
        ev=evidence(x,seg,True)
        self.assertEqual(len(ev['evidence']),2)
        self.assertEqual(len(ev['contradictions']),1)
        self.assertEqual(ev['not_observable'],list('OEAN'))
        self.assertRaises(ValueError,evidence,x,seg,False)
        for q in ('invented','I PLAN','x '*16,''):
            self.assertRaises(ValueError,evidence,dict(evidence=[dict(R,quote=q)]),dict(s01=seg['s01']+'x '*17),False)
        p={t:[] for t in T}
        p['C']=[dict(ref='e1',observation='score 85')]
        self.assertRaises(ValueError,profile,p,dict(evidence={'e1':R}))
    def test_resume(self):
        fake=Fake()
        def stop(*args):
            if fake.calls==8:
                raise KeyboardInterrupt
            return fake(*args)
        def go(backend):
            return execute(fixture(5),self.path,backend,'v1','hash','train')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertRaises(KeyboardInterrupt,go,stop)
            preds,s=go(fake)
            self.assertEqual(fake.calls,5*21)
            self.assertEqual(go(fake)[0],preds)
            self.assertEqual(fake.calls,5*21)
        self.assertEqual(s['quote_rate'],1)
        self.assertEqual(s['conditions']['C4']['unsupported_pct']['N'],100)
        self.assertEqual(audit(self.path),5)
        for sysmsg,user in fake.messages:
            if 'Build a behavioral' in sysmsg['content']:
                self.assertNotIn('project',user['content'])
            self.assertNotIn('user_id',user['content'])
        self.assertEqual(len([1 for s,u in fake.messages if 'Extract up' in s['content']]),10)
    def test_repair(self):
        fake=Fake()
        def broken(m,l):
            out=fake(m,l)
            if fake.calls==1:
                out['raw']='{'
            return out
        call=Session(broken,self.path,'v1','hash','u')
        self.assertEqual(predict(1,['ok'],call)[0]['O'],50)
        self.assertEqual(fake.calls,2)
        call=Session(lambda m,l:dict(raw='{}'),self.path,'v1','hash','u2')
        self.assertRaises(Invalid,predict,1,['ok'],call)
        self.assertEqual(len(call.events),2)
    def test_manifest(self):
        path=self.path
        db=Benchmark(path,create(path))
        self.assertEqual(len(db.labels('train')),28)
        self.assertEqual(db.texts(db.ids('train')),fixture(28))
        rows=table(path/'manifest.csv')
        rows[-1]['user_id']=rows[0]['user_id']
        save(path/'manifest.csv',rows)
        self.assertRaises(ValueError,Benchmark,path,db.hash)
        self.assertRaises(ValueError,Benchmark,path,seal(path))
    def test_stats(self):
        y={str(i):dict.fromkeys(T,i) for i in range(12)}
        pred={f'C{i}':y.copy() for i in range(1,6)}
        pred['C2']={u:dict.fromkeys(T,100-int(u)) for u in y}
        pred['C5']['0']=dict.fromkeys(T,None)
        result=evaluate(y,y,pred,self.path,'mean',2000)
        self.assertIsNone(result['mean'])
        self.assertAlmostEqual(result['C2'],-1)
        self.assertAlmostEqual(result['C1'],1)
        self.assertEqual(read(self.path/'missing.json')['C5']['E'],1)
        rows=table(self.path/'paired.csv')
        self.assertAlmostEqual(float(rows[0]['value']),-2)
        self.assertAlmostEqual(float(rows[12]['value']),2)
        self.assertEqual(int(rows[0]['defined_draws']),2000)
        self.assertEqual(choose(dict(v1=.2,v2=.219)),'v1')
        self.assertEqual(choose(dict(v1=.2,v2=.23)),'v2')
