import unittest, tempfile, contextlib, io
from unittest.mock import patch
from run import *
from common import *
from pipeline import evidence,profile,blocks,score,scores
import numpy as np

def fixture(n=40):
    return {f'u_{i:032x}':[f'I plan my work every weekend for project {i} task {j}' for j in range(91)] for i in range(n)}

def create(path,n=40):
    from shared_benchmark.contract import BenchmarkRecord, write_manifest
    records=[]
    for i,(uid,text) in enumerate(fixture(n).items()):
        split='train' if i<int(.7*n) else 'validation' if i<int(.85*n) else 'test'
        records.append(BenchmarkRecord(uid,split,tuple(text),tuple(float(i) for _ in T)))
    # An approved-status fixture tests the production gate; no real data or approval is implied.
    m=write_manifest(path,records,manifest_id='fixture',manifest_version='fixture-v1',
        status='approved',dataset={'name':'synthetic-test','version':'1','sources':[{'name':'fake','sha256':'0'*64}]},
        preprocessing={'protocol_version':'fixture','parameters':{},'code_version':'fixture'},
        split={'split_id':'fixture','method':'synthetic','seed':42,'ratios':[.7,.15,.15]})
    return m.content_hash

def seal(path):
    # Deliberately reseal corrupted fixture bytes, to test semantic validation after integrity checks.
    from shared_benchmark.contract import canonical_digest
    header=read(path/'manifest.json')
    header['records_sha256']=sha(path/'users.jsonl')
    save(path/'manifest.json',header)
    return canonical_digest(header)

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
        if limit==CFG['limits']['E']:
            x=dict(evidence=[R])
            if 'not_observable' in s:
                x.update(contradictions=[],not_observable=list('OEAN'))
        elif limit==CFG['limits']['P']:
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
    def test_questionnaire_formats(self):
        source={'s01':'Fictional source'}
        ids=[40,48]
        canonical=[[40,3,'none'],[48,4,'supported']]
        named=[{'item_id':i,'answer':a,'basis':b} for i,a,b in canonical]
        for form in (canonical,named,{'source':source,'items':canonical},{'source':source,'items':named}):
            self.assertEqual(questionnaire_ratings(form,ids,source),canonical)
        for bad in ({'source':source,'items':[[40,'question'],[48,'question']]},
                    {'source':{},'items':canonical}, {'source':source,'items':canonical,'extra':True},
                    [[40,3,'none'],[40,4,'supported']], [[40,6,'none'],[48,4,'supported']],
                    [{'item_id':40,'answer':3,'basis':'none','extra':True},named[1]],
                    [[40,True,'supported'],[48,4,'supported']]):
            self.assertRaises(ValueError,questionnaire_ratings,bad,ids,source)

    def test_neutral_correction_audit(self):
        raw=[[40,1,'none'],[48,4,'supported']]
        self.assertEqual(questionnaire_ratings(raw,[40,48],{}),[[40,3,'none'],[48,4,'supported']])
        self.assertEqual(neutral_correction_count(raw),1)
        self.assertEqual(raw[0],[40,1,'none'])
        class Conflicted(Fake):
            def __call__(self,messages,limit):
                out=super().__call__(messages,limit)
                if limit==200:
                    rows=parse(out['raw']); rows[0][1]=1
                    out['raw']=json.dumps(rows)
                return out
        with contextlib.redirect_stdout(io.StringIO()):
            _,summary=execute(fixture(1),self.path,Conflicted(),'v1','audit','train')
        self.assertEqual(summary['neutral_corrected_items'],15)
        self.assertEqual(summary['accepted_questionnaire_items'],150)
        for method in ('C2','C4','C5'):
            self.assertEqual(summary['conditions'][method]['statuses'],{'ok_repaired':1})
            self.assertEqual(summary['conditions'][method]['neutral_corrected_items'],5)
        event=next(read(p) for p in (self.path/'calls').glob('*.json') if read(p).get('neutral_corrections'))
        self.assertEqual(parse(event['raw'])[0][1],1)
        self.assertEqual(event['value'][0][1],3)

    def test_evidence_spans_lossless(self):
        from pipeline import evidence_segments
        comments=["Short original comment.", "  ".join(f"word{i}" for i in range(37))]
        spans=evidence_segments(comments)
        self.assertEqual(list(spans),["s01","s02_01","s02_02","s02_03"])
        self.assertTrue(all(1<=len(v.split())<=15 for v in spans.values()))
        self.assertTrue(all(v in comments[1] for k,v in spans.items() if k.startswith("s02")))
        self.assertEqual(" ".join(spans.values()).split()," ".join(comments).split())
        calls=[]
        def inspect(stage,scope,data,validator,extra):
            calls.append((stage,data))
            if stage=="D": return dict.fromkeys(T,50)
            if stage=="E": return validator({"evidence":[],"contradictions":[],"not_observable":list(T)})
            if stage=="P": return validator({**{t:[] for t in T},"contradictions":[],"not_observable":list(T)})
            raise AssertionError(stage)
        predict(1,comments,inspect)
        self.assertEqual(calls[0][1],{"s01":comments[0],"s02":comments[1]})
        calls.clear()
        predict(3,comments,inspect)
        self.assertEqual(calls[0],("E",spans))

    def test_third_questionnaire_attempt(self):
        attempts=[]
        def backend(messages,limit):
            attempts.append(messages[0]["content"])
            response=[] if len(attempts)<3 else [[40,3,"none"],[48,4,"supported"]]
            return dict(raw=json.dumps(response),seconds=0.1,input_tokens=1,output_tokens=1,vram=0,at_limit=False)
        call=Session(backend,self.path,"v1","test","u")
        data={"source":{},"items":[[40,"example"],[48,"example"]]}
        result=call("Q","regular",data,lambda x:questionnaire_ratings(x,[40,48],{}),None)
        self.assertEqual(result,[[40,3,"none"],[48,4,"supported"]])
        self.assertEqual(len(set(attempts)),3)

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
        requested=list(reversed(db.ids('train')[:3]))
        self.assertEqual(list(db.texts(requested)),requested)
        self.assertRaises(ValueError,db.texts,[requested[0],requested[0]])
        self.assertRaises(ValueError,db.texts,['unknown'])
        rows=[parse(line) for line in (path/'users.jsonl').read_text().splitlines()]
        rows[-1]['user_key']=rows[0]['user_key']
        save(path/'users.jsonl',''.join(json.dumps(r)+'\n' for r in rows))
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
