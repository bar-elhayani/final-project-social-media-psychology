import time, datetime, statistics
from collections import Counter
from pipeline import *
from sensitivity import wording

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

class Invalid(Exception):
    pass

class Session:
    def __init__(self,backend,out,version,config,uid):
        self.backend,self.out,self.version,self.config,self.uid=backend,out,version,config,uid
        self.events=[]

    def __call__(self,stage,scope,data,validator,extra):
        system='\n'.join(prompt(k) for k in ('system',wording(self.version,stage),stage,extra) if k)
        for attempt in range(3 if stage=='Q' else 2):
            messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(data,ensure_ascii=False))]
            if attempt:
                messages[0]['content']+='\n'+prompt('repair')
                if stage=='E':
                    messages[0]['content']+='\nEvidence repair: use ONE exact short span per quote. Copy that input span verbatim or a shorter contiguous portion. Do not combine neighboring spans. Keep observations and JSON compact.'
                if stage=='P':
                    by_trait={t:[i for i,r in data['evidence'].items() if r['trait']==t] for t in T}
                    messages[0]['content']+='\nProfile repair: use every listed ID exactly once, under exactly this trait: '+json.dumps(by_trait)+'. Write one entry per ID; do not skip or merge IDs. Use no digits in observations.'
                if stage=='Q':
                    ids=[i for i,_ in data['items']]
                    messages[0]['content']+='\nQuestionnaire repair '+str(attempt)+': Return exactly '+str(len(ids))+' rows; the required IDs are '+json.dumps(ids)+'. For each ID use [ID, integer from 1 to 5, "supported" or "none"]. The basis "none" requires answer 3; non-neutral answers require evidence. No additional fields or text. Verify all IDs exactly once and use the specified positional JSON arrays.'
            key=digest([self.config,self.uid,scope,messages,CFG['limits'][stage]])
            path=self.out/'calls'/(key+'.json')
            # Only reuse the unmodified validation reference. Scope separates C5.
            if self.out.name.startswith('validation-') and self.version!='v1' and not path.exists():
                ref=self.out.parent/'validation-v1'
                if (ref/'complete.json').exists():
                    meta=read(ref/'complete.json')
                    if self.config==digest([meta['signature'],self.version]):
                        refkey=digest([digest([meta['signature'],'v1']),self.uid,scope,messages,CFG['limits'][stage]])
                        source=ref/'calls'/(refkey+'.json')
                        if source.exists():
                            cached=read(source)
                            if cached['valid'] or 'error' not in cached:
                                save(path,dict(cached,key=key,reused_from=refkey))
            hit=path.exists()
            if hit:
                event=read(path)
            else:
                start=time.perf_counter()
                try:
                    event=self.backend(messages,CFG['limits'][stage])
                except (RuntimeError,ValueError) as exc:
                    event=dict(error='OOM' if 'OOM' in str(exc) else type(exc).__name__,
                               seconds=time.perf_counter()-start,input_tokens=0,output_tokens=0,vram=0,at_limit=False)
                event.update(stage=stage,scope=scope,attempt=attempt,key=key,time=now(),
                             json_valid=False,valid=False,quotes=0,matches=0)
                if 'error' not in event:
                    try:
                        x=parse(event['raw'])
                        event['json_valid']=True
                        if stage=='E' and isinstance(x,dict) and type(x.get('evidence'))==list:
                            event['quotes']=len(x['evidence'])
                            for r in x['evidence']:
                                if isinstance(r,dict) and isinstance(r.get('quote'),str) and isinstance(r.get('segment'),str):
                                    q=r['quote']
                                    event['matches']+=int(1<=len(q.split())<=15 and q in data.get(r['segment'],''))
                        event['value']=validator(x)
                        if stage=='Q': event['neutral_corrections']=neutral_correction_count(x)
                        event['valid']=True
                    except (ValueError,KeyError,TypeError,IndexError,OverflowError):
                        pass
                save(path,event)
            self.events.append(dict(key=key,hit=hit))
            if 'error' in event:
                raise RuntimeError(event['error'])
            if event['valid']:
                return event['value']
        raise Invalid()

def execute(users,out,backend,version,config,split):
    out.mkdir(exist_ok=True,parents=True)
    for j,(uid,segments) in enumerate(users.items(),1):
        for c in range(1,6):
            method=f'C{c}'
            path=out/'rows'/method/(uid+'.json')
            if path.exists():
                check(read(path)['config']==config,'changed configuration')
                continue
            call=Session(backend,out,version,config,uid)
            start=time.perf_counter()
            try:
                values,unsupported=predict(c,segments,call)
                status='ok_repaired' if any(read(out/'calls'/(e['key']+'.json'))['attempt'] or
                    read(out/'calls'/(e['key']+'.json')).get('neutral_corrections',0) for e in call.events) else 'ok'
            except (Invalid,RuntimeError) as exc:
                values,unsupported=dict.fromkeys(T,None),None
                status='invalid_output' if isinstance(exc,Invalid) else 'runtime_error'
            row=dict(user_id=uid,split=split,method='A1-'+method,run_id=out.name+'-'+config[:12],
                     **values,calibrated='false',status=status,runtime_s=time.perf_counter()-start)
            save(path,dict(row=row,unsupported=unsupported,events=call.events,config=config,finished=now()))
        print(now(),j,'of',len(users),flush=True)
    return summarize(out,list(users))

def summarize(out,ids):
    calls={p.stem:read(p) for p in (out/'calls').glob('*.json')}
    stats,preds={},{}
    unique=set()
    wall=Counter()
    total=hits=0
    for c in range(1,6):
        m=f'C{c}'
        logs=[read(out/'rows'/m/(u+'.json')) for u in ids]
        rows=[l['row'] for l in logs]
        save(out/f'{m}.csv',rows)
        preds[m]={r['user_id']:r for r in rows}
        events=[e for l in logs for e in l['events']]
        total+=len(events)
        hits+=sum(e['hit'] for e in events)
        keys={e['key'] for e in events}
        marginal=keys-unique
        unique.update(keys)
        for r in rows:
            wall[r['user_id']]+=r['runtime_s']
        valid=[r for r in rows if r['status'].startswith('ok')]
        stats[m]=dict(coverage=len(valid)/len(ids),failure_rate=1-len(valid)/len(ids),
            statuses=dict(Counter(r['status'] for r in rows)),
            neutral_corrected_items=sum(calls[k].get('neutral_corrections',0) for k in keys),
            accepted_questionnaire_items=sum(len(calls[k]['value']) for k in keys if calls[k]['stage']=='Q' and calls[k]['valid']),
            standalone_s=sum(calls[k]['seconds'] for k in keys),
            incremental_s=sum(calls[k]['seconds'] for k in marginal),
            wall_s=sum(r['runtime_s'] for r in rows),
            prediction_sd={t:statistics.pstdev(r[t] for r in valid) if valid else None for t in T},
            unsupported_pct={t:statistics.mean(l['unsupported'][t] for l in logs if l['unsupported'])
                if any(l['unsupported'] for l in logs) else None for t in T})
    events=[calls[k] for k in sorted(unique)]
    stages={}
    for s in 'EPDQ':
        a=[e for e in events if e['stage']==s]
        seconds=sum(e['seconds'] for e in a)
        tokens=sum(e['output_tokens'] for e in a)
        stages[s]=dict(calls=len(a),seconds=seconds,input_tokens=sum(e['input_tokens'] for e in a),
                       output_tokens=tokens,tokens_s=tokens/seconds if seconds else None,
                       at_limit=sum(e['at_limit'] for e in a),repairs=sum(e['attempt']>0 for e in a),
                       json_rate=sum(e['json_valid'] for e in a)/len(a) if a else None)
    quotes=sum(e['quotes'] for e in events)
    summary=dict(users=len(ids),conditions=stats,stages=stages,peak_vram=max(e['vram'] for e in events),
            quote_rate=sum(e['matches'] for e in events)/quotes if quotes else None,
            neutral_corrected_items=sum(e.get('neutral_corrections',0) for e in events),
            accepted_questionnaire_items=sum(len(e['value']) for e in events if e['stage']=='Q' and e['valid']),
            neutral_corrected_calls=sum(e.get('neutral_corrections',0)>0 for e in events),
            cache_rate=hits/total,repairs=sum(e['attempt']>0 for e in events),
            repair_rate=sum(e['attempt'] for e in events)/max(1,sum(not e['attempt'] for e in events)),
            errors=dict(Counter(e['error'] for e in events if 'error' in e)),
            total_s=sum(wall.values()),mean_s=statistics.mean(wall.values()),median_s=statistics.median(wall.values()))
    save(out/'runtime.json',summary)
    save(out/'timing.csv',[dict(user_id=u,seconds=s) for u,s in wall.items()])
    return preds,summary

def audit(out):
    examples=[]
    for p in sorted((out/'calls').glob('*.json')):
        e=read(p)
        if e['stage']=='E' and e['valid'] and e['scope']=='regular':
            for r in e['value']['evidence'].values():
                examples.append({k:r[k] for k in ['quote','behavior','trait','direction','strength']})
    random.Random(42).shuffle(examples)
    rows=[]
    for i,r in enumerate(examples[:50],1):
        for k in ['quote','behavior']:
            r[k]=re.sub(r'https?://\S+|(?:/?[ur]/|@)\w+|\S+@\S+|\d{5,}','[redacted]',r[k])
            if r[k].lstrip().startswith(('=','+','-','@')):
                r[k]="'"+r[k]
        rows.append(dict(example=i,**r,relevant='',notes=''))
    if rows:
        for reviewer in (1,2):
            save(out/f'review{reviewer}.csv',rows)
    return len(rows)
