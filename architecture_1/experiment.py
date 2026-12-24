import time, datetime, statistics
from collections import Counter
from pipeline import *
from sensitivity import wording
from q_audit import canonical, diagnostic, metrics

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
        messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(data,ensure_ascii=False))]
        for attempt in range(2):
            if attempt:
                messages[0]['content']+='\n'+prompt('repair')
                if stage=='Q':
                    messages[0]['content']+=' Return only triples for IDs '+str([i for i,_ in data['items']])+'. Never repeat the input. For every none use 3. Never change basis merely to satisfy validation.'
                if stage=='P':
                    messages[0]['content']+=' Exact ref checklist by trait: '+json.dumps({t:[k for k,v in data['evidence'].items() if v['trait']==t] for t in T})+'. Output one observation per listed ref.'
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
                    event=dict(**diagnostic(exc),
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
                        if stage=='Q':
                            x=canonical(x,[i for i,_ in data['items']],attempt==1,event)
                        event['value']=validator(x)
                        event['valid']=True
                    except (ValueError,KeyError,TypeError,IndexError,OverflowError,RecursionError) as exc:
                        allowed={'wrapper','count','fields','echo_or_shape','id_or_range','basis','unknown_id','none_conflict','item coverage','duplicate key','profile_refs'}
                        event['reason']=str(exc) if str(exc) in allowed else ('schema' if event['json_valid'] else 'json')
                save(path,event)
            self.events.append(dict(key=key,hit=hit))
            if 'error' in event:
                print('backend failure',stage,scope,attempt,event['error'],event.get('frames',[]),flush=True)
                raise RuntimeError(event['error'])
            if event['valid']:
                return event['value']
        raise Invalid()

def execute(users,out,backend,version,config,split):
    out.mkdir(exist_ok=True,parents=True)
    import threading
    from batching import dispatch
    size=int(os.getenv('A1_BATCH','1'))
    check(1<=size<=32)
    resumed=(out/'calls').exists() or (out/'rows').exists()
    started=time.perf_counter()
    lock=threading.Lock()
    completed=0
    def worker(uid,segments,backend):
        nonlocal completed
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
                status='ok_repaired' if any(read(out/'calls'/(e['key']+'.json'))['attempt'] for e in call.events) else 'ok'
            except (Invalid,RuntimeError) as exc:
                values,unsupported=dict.fromkeys(T,None),None
                status='invalid_output' if isinstance(exc,Invalid) else 'runtime_error'
            changes=[d for e in call.events for d in read(out/'calls'/(e['key']+'.json')).get('changes',[])]
            if changes and status.startswith('ok'):
                status='ok_protocol_corrected'
            row=dict(user_id=uid,split=split,method='A1-'+method,run_id=out.name+'-'+config[:12],
                     **values,calibrated='false',status=status,runtime_s=time.perf_counter()-start)
            save(path,dict(row=row,changes=changes,unsupported=unsupported,events=call.events,config=config,finished=now()))
        with lock:
            completed+=1
            elapsed=time.perf_counter()-started
            print(now(),completed,'of',len(users),'ETA min',round(elapsed*(len(users)-completed)/completed/60,1),flush=True)
    if size>1 and hasattr(backend,'batch'):
        dispatch(users,worker,backend,size)
    else:
        for uid,segs in users.items():
            worker(uid,segs,backend)
    wall_file=out/'execution.json'
    if not wall_file.exists():
        save(wall_file,dict(seconds=time.perf_counter()-started,batch=size,resumed=resumed))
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
        stats[m]=dict(**metrics(logs,calls),coverage=len(valid)/len(ids),failure_rate=1-len(valid)/len(ids),
            statuses=dict(Counter(r['status'] for r in rows)),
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
                       at_limit=sum(e['at_limit'] for e in a),repairs=sum(e['attempt'] for e in a),
                       json_rate=sum(e['json_valid'] for e in a)/len(a) if a else None)
    quotes=sum(e['quotes'] for e in events)
    summary=dict(validation_failures=dict(Counter(e['reason'] for e in events if 'reason' in e)),
            conflicts_all_attempts=sum(e.get('conflicts',0) for e in events),
            applied_items_all_calls=sum(len(e.get('changes',[])) for e in events),
            normalized_calls=sum(bool(e.get('wrapped') or e.get('object_rows')) for e in events),
            users=len(ids),conditions=stats,stages=stages,peak_vram=max(e['vram'] for e in events),
            quote_rate=sum(e['matches'] for e in events)/quotes if quotes else None,
            cache_rate=hits/total,repairs=sum(e['attempt'] for e in events),
            repair_rate=sum(e['attempt'] for e in events)/max(1,sum(not e['attempt'] for e in events)),
            errors=dict(Counter(e['error'] for e in events if 'error' in e)),
            total_s=sum(wall.values()),mean_s=statistics.mean(wall.values()),median_s=statistics.median(wall.values()))
    if (out/'execution.json').exists():
        session=read(out/'execution.json')
        summary.update(batch=session['batch'],elapsed_s=session['seconds'],resumed=session['resumed'])
        if not session['resumed']:
            summary['throughput_s_per_user']=session['seconds']/len(ids)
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
