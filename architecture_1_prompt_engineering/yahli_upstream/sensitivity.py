"""Validation-only one-stage contrasts, distinct from the main factorial design."""
from common import *

def candidates(revisions):
    check(set(revisions)==set('EPDQ'))
    versions=['v1']
    for stage in 'EPDQ':
        n=revisions[stage]
        check(type(n)==int and 1<=n<=3,'one to three versions per stage')
        versions.extend(stage+str(i) for i in range(2,n+1))
    return versions

def wording(version,stage):
    check(version in candidates(CFG['stage_versions']))
    return 'v'+version[1] if version.startswith(stage) else 'v1'

def stability(backend,segments):
    from pipeline import prompt
    messages=[dict(role='system',content='\n'.join(prompt(k) for k in ('system','v1','D'))),
              dict(role='user',content=json.dumps({f's{i:02}':s for i,s in enumerate(segments,1)},ensure_ascii=False))]
    trials=[]
    for _ in range(20):
        # Deliberately call the backend directly. Never repair or consult Session.
        try:
            event=backend(messages,CFG['limits']['D'])
            raw=event.pop('raw')
            event['raw_hash']=digest(raw)
            try:
                event['score_hash']=digest(scores(parse(raw)))
            except (ValueError,TypeError):
                event['score_hash']=None
        except (ValueError,RuntimeError) as e:
            event=dict(error=type(e).__name__,raw_hash=None,score_hash=None)
        trials.append(event)
    valid=[e['score_hash'] for e in trials if e['score_hash']]
    return dict(n=20,input_hash=digest(messages),valid=len(valid),distinct=len(set(valid)),
                raw_distinct=len({e['raw_hash'] for e in trials}),stable=len(valid)==20 and len(set(valid))==1,trials=trials)

def selection(base,signature):
    from run import choose
    results={}
    rows=[]
    for v in candidates(CFG['stage_versions']):
        r=read(base/('validation-'+v)/'complete.json')
        check(r['signature']==signature)
        target='C3' if v.startswith('D') else 'C4'
        value=r['macro'][target]
        if v=='v1':
            ref=r['macro']
        delta=value-ref[target] if value is not None and ref[target] is not None else None
        rows.append(dict(variant=v,target=target,macro=value,change=delta,passed=r['passed'],**r['macro']))
        if target=='C4':
            results[v]=value if r['passed'] else None
    save(base/'sensitivity.csv',rows)
    return choose(results),results
