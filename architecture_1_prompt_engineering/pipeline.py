from common import *

def prose(s):
    check(type(s)==str and s.strip() and len(s)<=300)
    check(not re.search(r'\d|%|\b(score\w*|percentile\w*|ratings?|diagnos\w*|disorder\w*|clinical\w*|out of)\b',s,re.I))

def evidence(x,segs,full):
    extra={'contradictions','not_observable'} if full else set()
    check(type(x)==dict and set(x)=={'evidence'}|extra)
    rows=x['evidence']
    check(type(rows)==list and len(rows)<=10)
    verified={}
    for r in rows:
        check(type(r)==dict and set(r)==set('segment quote behavior trait direction strength'.split()))
        check(all(type(v)==str for v in r.values()))
        check(r['trait'] in list(T) and r['direction'] in ('low','high') and r['strength'] in ('weak','strong'))
        prose(r['behavior'])
        q=r['quote']
        if 1<=len(q.split())<=15 and q in segs.get(r['segment'],''):
            verified['e'+str(len(verified)+1)]=r
    check(not rows or verified,'no verified evidence')
    out={'evidence':verified}
    if full:
        check(type(x['not_observable'])==list and all(t in list(T) for t in x['not_observable']))
        check(type(x['contradictions'])==list)
        for c in x['contradictions']:
            check(type(c)==dict and set(c)=={'trait','segments'} and c['trait'] in list(T))
            check(type(c['segments'])==list and len(c['segments'])==2 and all(type(s)==str for s in c['segments']))
        # Derive conflict links and missing domains only from accepted observations.
        v=list(verified.values())
        out['contradictions']=[dict(trait=a['trait'],segments=[a['segment'],b['segment']])
            for a in v for b in v if a['trait']==b['trait'] and a['direction']=='high' and b['direction']=='low']
        out['not_observable']=[t for t in T if not any(r['trait']==t for r in v)]
    return out

def profile(x,ev):
    meta={k:v for k,v in ev.items() if k!='evidence'}
    check(type(x)==dict and set(x)==set(T)|set(meta))
    check(all(x[k]==v for k,v in meta.items()))
    refs=[]
    for t in T:
        check(type(x[t])==list)
        for r in x[t]:
            check(type(r)==dict and set(r)=={'ref','observation'})
            prose(r['observation'])
            check(ev['evidence'].get(r['ref'],{}).get('trait')==t)
            refs.append(r['ref'])
    check(sorted(refs)==sorted(ev['evidence']))
    return x

def prompt(key):
    return (ROOT/'prompts'/f'{key}.txt').read_text(encoding='utf8').strip()

def evidence_segments(segments,max_words=15):
    """Present exact, ordered short spans for evidence extraction only.

    Each token appears once, in its original comment and order. Span text
    is a literal substring, not paraphrased or normalized.
    """
    out={}
    for i,text in enumerate(segments,1):
        words=list(re.finditer(r"\S+",text))
        if len(words)<=max_words:
            out[f"s{i:02}"]=text
        else:
            for j,start in enumerate(range(0,len(words),max_words),1):
                end=min(start+max_words,len(words))-1
                out[f"s{i:02}_{j:02}"]=text[words[start].start():words[end].end()]
    return out

def predict(condition,segments,call):
    check(condition in range(1,6))
    data={f's{i:02}':s for i,s in enumerate(segments,1)}
    full=condition!=5
    scope='regular' if full else 'ablation'
    if condition>=3:
        # C1/C2 still receive their original comments; all evidence conditions
        # receive the same literal short spans, with no discarded text.
        source=evidence_segments(segments)
        ev=call('E',scope,source,lambda x:evidence(x,source,full),'full' if full else None)
        data=call('P',scope,ev,lambda x:profile(x,ev),'preserve' if full else None)
    if condition in (1,3):
        return call('D',scope,data,scores,None),None
    rows=[]
    for block in blocks():
        rows.extend(call('Q',scope,dict(source=data,items=block),
                         lambda x:questionnaire_ratings(x,[i for i,_ in block],data),None))
    return score(rows)
