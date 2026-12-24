import argparse, subprocess, sys, importlib.metadata as md
from benchmark import Benchmark
from experiment import *
from evaluate import evaluate
from gpu import GPU, diagnostics
from sensitivity import candidates, selection, stability

def identity():
    paths=[*ROOT.glob('*.py'),*ROOT.glob('configs/*.json'),*ROOT.glob('prompts/*.txt'),ROOT/'requirements.txt']
    git=subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'],capture_output=True,text=True)
    return dict(files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                git=git.stdout.strip() or 'unversioned',python=sys.version,
                versions={k:md.version(k) for k in ['torch','numpy','scipy','transformers','bitsandbytes','accelerate','tokenizers','safetensors']})

def passed(s):
    return (s['quote_rate'] or 0)>=.90 and min(v['coverage'] for v in s['conditions'].values())>=.95

def choose(results):
    ok=[v for v,r in results.items() if r is not None]
    check(ok,'no eligible configuration')
    best=max(ok,key=results.get)
    return next(v for v in ok if v==best or round(results[best]-results[v],12)<.02)

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['hardware','check','smoke','pilot','validation','freeze','test','evaluate','report'])
    p.add_argument('--approved',action='store_true')
    p.add_argument('--team-locked',action='store_true')
    if os.getenv('A1_FAST')=='1':
        CFG['stage_versions']=dict.fromkeys('EPDQ',1)
    variants=candidates(CFG['stage_versions'])
    p.add_argument('--version',choices=variants,default='v1')
    a=p.parse_args()
    phase=a.phase
    if phase=='hardware':
        print(diagnostics())
        return
    check(Path(os.environ['A1_PRIVATE']).is_absolute())
    private=Path(os.environ['A1_PRIVATE']).resolve()
    check(private.is_absolute() and not private.is_relative_to(ROOT) and 'onedrive' not in str(private).lower())
    import fcntl
    with (private/'.a1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_locked(private,a,phase,variants)

def run_locked(private,a,phase,variants):
    if os.getenv('A1_SOURCE')=='bar':
        from bar_data import Shared
        db=Shared()
    else:
        db=Benchmark(private/'benchmark',os.environ['A1_DIGEST'])
    counts={s:len(db.ids(s)) for s in ('train','validation','test')}
    if phase=='check':
        db.texts(db.ids('train'))
        db.labels('train')
        print(counts,db.hash)
        print('3h combined target seconds per user',10800/(counts['validation']+counts['test']))
        return
    check(os.getenv('A1_CONTRACT_REVIEWED')=='yes','review shared contract and privacy before running')
    base=private/'runs'/db.hash
    base.mkdir(parents=True,exist_ok=True)
    policy=os.environ['A1_POLICY']
    check(policy in ('mean','paired_complete'))
    source=identity()
    common=dict(source=source,config=CFG,manifest=db.hash,version=db.version,policy=policy)
    common['batch']=int(os.getenv('A1_BATCH','1'))
    signature=digest(common)
    frozen=base/'frozen.json'
    if phase in ('validation','freeze','test','evaluate','report'):
        check(a.approved,'full run approval required')
        pilot=read(base/'pilot'/'complete.json')
        check(pilot['signature']==signature and pilot['passed'],'pilot gate')
    if phase in ('smoke','pilot','validation','freeze'):
        check(not frozen.exists(),'already frozen')
    if phase=='validation' and a.version!='v1':
        check(read(base/'validation-v1'/'complete.json')['signature']==signature,'reference required')
    if phase=='freeze':
        version,results=selection(base,signature)
        save(frozen,dict(signature=signature,selected=version,results=results,time=now(),config=digest([signature,version])))
        print(read(frozen))
        return
    version=a.version if phase=='validation' else 'v1'
    if phase in ('test','evaluate','report'):
        check(a.team_locked,'confirm team lock')
        f=read(frozen)
        version=f['selected']
        check(f['signature']==signature and f['config']==digest([signature,version]))
        phase_dir='test'
    else:
        phase_dir=phase+'-'+version if phase=='validation' else phase
    out=base/phase_dir
    config=digest([signature,version])
    if phase in ('report','evaluate'):
        check(read(out/'complete.json')['signature']==signature)
        if phase=='report':
            from figures import report
            report(out)
        else:
            print(read(out/'evaluation.json'))
        return
    if phase=='pilot':
        smoke=read(base/'smoke'/'complete.json')
        check(smoke['signature']==signature and smoke['passed'],'smoke gate')
    if (out/'complete.json').exists():
        print('Already complete')
        return
    split='train' if phase in ('smoke','pilot') else phase
    ids=db.ids(split)
    if split=='train':
        random.Random(42).shuffle(ids)
        n=5 if phase=='smoke' else 30
        check(len(ids)>=n)
        ids=ids[:n]
    users=db.texts(ids)
    manifest=out/'run.json'
    if manifest.exists():
        check(read(manifest)['hash']==config,'incompatible resume')
    else:
        save(manifest,dict(**common,hash=config,prompt=version,start=now(),hardware=diagnostics()))
    start=time.perf_counter()
    backend=GPU()
    load=time.perf_counter()-start
    preds,s=execute(users,out,backend,version,config,split)
    import resource
    meta=read(manifest)
    meta.update(end=now(),load_s=load,wall_current_session_s=time.perf_counter()-start,
                peak_ram_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,peak_vram=s['peak_vram'])
    save(manifest,meta)
    macro={}
    if phase=='smoke':
        # Independent repeated calls bypass the cache.
        save(out/'repeat.json',stability(backend,next(iter(users.values()))))
    if phase=='pilot':
        count=audit(out)
        lines=['# דוח פיילוט Train',f"נמדדו {len(ids)} משתמשים. נבחרו {count} דוגמאות לבדיקה ידנית.",
               f"זמן ממוצע למשתמש {s['mean_s']:.2f} שניות. עלות כספית תלויה בתעריף השרת."]
        for k in ('validation','test'):
            factor=counts[k]/len(ids)/3600
            lines.append(f"## {k} · {counts[k]} משתמשים · סבב יחיד")
            for m,r in s['conditions'].items():
                lines.append(f"- {m} בנפרד {r['standalone_s']*factor:.2f} שעות, בתוספת למטמון {r['incremental_s']*factor:.2f} שעות")
            lines.append(f"סה״כ משוער על כרטיס אחד {s['total_s']*factor:.2f} שעות, ללא תור וטעינה.")
        stage_cost={k:r['seconds'] for k,r in s['stages'].items()}
        # Upper bound on changed descendants. Direct raw paths do not depend on E/P.
        c=s['conditions']
        extra={'D':stage_cost['D'],'Q':stage_cost['Q'],
               'E':sum(c[k]['incremental_s'] for k in ('C3','C4','C5'))}
        extra['P']=max(0,extra['E']-stage_cost['E'])
        val=s['total_s']+sum(extra[v[0]] for v in variants[1:])
        hours=(val*counts['validation']+s['total_s']*counts['test'])/len(ids)/3600
        lines.append(f"זמן משוער עבור {len(variants)} גרסאות ולמבחן עם שימוש חוזר {hours:.2f} שעות GPU. ללא שימוש חוזר בין גרסאות {s['mean_s']*(len(variants)*counts['validation']+counts['test'])/3600:.2f} שעות GPU.")
        if 'throughput_s_per_user' in s:
            sec=s['throughput_s_per_user']
            forecast=sec*(len(variants)*counts['validation']+counts['test'])/3600
            lines=[lines[0]]
            lines.append(f"תחזית לפי זמן קיר בפיילוט רציף, כולל כל הגרסאות וללא המתנה וטעינה: {forecast:.2f} שעות. זמני משתמשים חופפים בהרצה מקובצת.")
        if s.get('resumed'):
            lines=[lines[0], 'פיילוט שחודש. יש לסכם זמני קיר של כל ההקצאות לקבלת אומדן.']
        save(out/'pilot_he.md' ,'\n\n'.join(lines))
    if split!='train':
        if not (out/'evaluation.json').exists():
            train=db.labels('train')
            labels=db.labels(split)
            macro=evaluate(labels,train,preds,out,policy,CFG['bootstrap'])
            save(out/'mean.csv',[dict(user_id=r['user_id'],split=split,method='train_mean',run_id=out.name+'-'+config[:12],
                **{t:r[t] for t in T},calibrated='false',status='ok',runtime_s=0) for r in table(out/'mean.csv')])
            save(out/'evaluation.json',macro)
        macro=read(out/'evaluation.json')
    save(out/'complete.json',dict(signature=signature,passed=passed(s),macro=macro,finished=now()))
    print(s)

if __name__=='__main__':
    main()
