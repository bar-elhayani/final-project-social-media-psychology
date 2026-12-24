import csv, hashlib, json, os, random, re, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T = 'OCEAN'

def check(ok, message='schema'):
    if not ok:
        raise ValueError(message)

def unique(pairs):
    check(len(dict(pairs))==len(pairs),'duplicate key')
    return dict(pairs)

def parse(s):
    return json.loads(s,object_pairs_hook=unique,parse_constant=lambda _:check(False))

def read(p):
    return parse(p.read_text(encoding='utf8'))

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()

def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=p.parent,delete=False,newline='') as f:
        if p.suffix=='.csv':
            w=csv.DictWriter(f,fieldnames=list(x[0]))
            w.writeheader()
            w.writerows(x)
        elif isinstance(x,str):
            f.write(x)
        else:
            json.dump(x,f,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,p)

def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

CFG=read(ROOT/'configs/base.json')
ITEMS=read(ROOT/'configs/ipip50.json')['items']

def scores(x):
    check(type(x)==dict and set(x)==set(T))
    check(all(type(v) in (int,float) and 0<=v<=100 for v in x.values()),'score range')
    return {t:x[t] for t in T}

def blocks():
    rng=random.Random(42)
    groups=[[i for i in ITEMS if i['trait']==t] for t in ('O','C','E','A','ES')]
    for g in groups:
        rng.shuffle(g)
    for j in range(0,10,2):
        block=[(i['id'],i['text']) for g in groups for i in g[j:j+2]]
        rng.shuffle(block)
        yield block

def ratings(rows,ids):
    check(type(rows)==list and len(rows)==len(ids),'wrong number of questionnaire rows')
    for row in rows:
        check(type(row)==list and len(row)==3,'questionnaire row must contain three values')
        i,a,b=row
        check(type(i)==int and type(a)==int and 1<=a<=5,'invalid questionnaire ID or answer')
        check(b=='supported' or (b=='none' and a==3),'basis none requires neutral answer 3')
    check(sorted(r[0] for r in rows)==sorted(ids),'item coverage')
    return rows


def questionnaire_ratings(value, ids, source):
    """Canonicalize equivalent JSON; enforce the prespecified neutral default."""
    if type(value)==dict:
        check(set(value)=={'source','items'} and value['source']==source, 'questionnaire container')
        value=value['items']
    check(type(value)==list, 'questionnaire rows')
    normalized=[]
    for row in value:
        if type(row)==dict:
            check(set(row)=={'item_id','answer','basis'}, 'questionnaire row fields')
            row=[row['item_id'],row['answer'],row['basis']]
        check(type(row)==list and len(row)==3,'questionnaire row must contain three values')
        i,a,b=row
        check(type(i)==int and type(a)==int and 1<=a<=5,'invalid questionnaire ID or answer')
        check(b in ('none','supported'),'invalid questionnaire basis')
        # The study already defines unsupported items as neutral, independent of a contradictory raw rating.
        normalized.append([i,3 if b=='none' else a,b])
    return ratings(normalized,ids)


def neutral_correction_count(value):
    """Count contradictions in an already accepted raw questionnaire response."""
    if type(value)==dict:
        value=value['items']
    rows=([r['item_id'],r['answer'],r['basis']] if type(r)==dict else r for r in value)
    return sum(b=='none' and a!=3 for _,a,b in rows)

def score(rows):
    answers={i:(a,b) for i,a,b in ratings(rows,range(1,51))}
    sums=dict.fromkeys(T,0)
    unsupported=dict.fromkeys(T,0)
    for item in ITEMS:
        t='N' if item['trait']=='ES' else item['trait']
        a,b=answers[item['id']]
        sums[t]+=6-a if item['reverse'] else a
        unsupported[t]+=10*(b=='none')
    result={t:2.5*(sums[t]-10) for t in T}
    result['N']=100-result['N']
    return scores(result),unsupported
