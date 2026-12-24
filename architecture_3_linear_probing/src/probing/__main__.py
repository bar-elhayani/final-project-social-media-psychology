"""PREPARE is the default. Real operations require explicit command and approval."""
from __future__ import annotations
import argparse
import gc
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import tempfile
from pathlib import Path
import numpy as np
from .util import *
from .gates import Access
from .manifest import Manifest
from .store import Store
from .extract import FrozenQwen,extract_split,real_smoke,validate_config
from .probe import select,locked_predict
from .evaluate import *
from .controls import *

def versions():
    out={}
    for pkg in ("numpy","scipy","scikit-learn","pytest","PyYAML","matplotlib","torch","transformers","bitsandbytes","accelerate"):
        try: out[pkg]=md.version(pkg)
        except md.PackageNotFoundError: out[pkg]=None
    return out

def git_info():
    def run(*args):
        try:
            p=subprocess.run(["git",*args],capture_output=True,text=True,timeout=10)
            return p.stdout.strip() if p.returncode==0 else None
        except (OSError,subprocess.TimeoutExpired): return None
    return {"commit":run("rev-parse","HEAD"),"branch":run("branch","--show-current"),"dirty":bool(run("status","--porcelain")),"code_sha256":code_hash()}

def environment():
    gpu=None
    if shutil.which("nvidia-smi"):
        p=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],capture_output=True,text=True,timeout=15)
        if p.returncode==0: gpu=p.stdout.strip()
    return {"python":platform.python_version(),"platform":platform.system(),"cpu_count":os.cpu_count(),"free_disk_bytes":shutil.disk_usage(Path.cwd()).free,"gpu":gpu,"slurm":bool(shutil.which("sbatch")),"packages":versions(),"git":git_info()}

def prepare(args):
    from .adapter import TEAM_MANIFEST_V1
    result={"mode":"PREPARE","real_experiments":"NOT RUN","heldout":"NOT ACCESSED","environment":environment(),"config_hashes":{str(p):file_hash(p) for p in (args.config,args.probe_config)},"canonical_benchmark_sha256":TEAM_MANIFEST_V1,"required":["approved private root","authorized access to team-approved manifest.json/users.jsonl; steward projection and derived hash approval","immutable model/tokenizer revisions","compatible CUDA GPU/stack","canonical GTE baseline","separate team test locks and authorization"],"next_command":"RUN REAL EXPERIMENTS","test_status":"not run by prepare unless --software-tests supplied"}
    if args.software_tests:
        base=tempfile.mkdtemp(prefix=".swtest-",dir=Path.cwd())
        run=subprocess.run([sys.executable,"-m","pytest","-q","tests/probing","--basetemp",base],check=False)
        result["test_exit_code"]=run.returncode
        result["test_status"]="passed" if run.returncode==0 else "failed"
    atomic_json(args.state,result)
    print(json.dumps(result,indent=2))
    return int(result.get("test_exit_code",0))

def access(args):
    require(args.private_root is not None and args.approval is not None,"Provide authorized private root and approval record")
    return Access(args.private_root,read_json(args.approval),args.authorize)

def config(args,ac):
    c=yaml_config(args.config); p=yaml_config(args.probe_config)
    validate_config(c)
    require(ac.approval.get("extract_config_sha256")==digest(c) and ac.approval.get("probe_config_sha256")==digest(p),"Approved resolved config hashes required")
    require(len(p["alphas"])==13 and np.allclose(p["alphas"],np.logspace(0,6,13)) and p["shuffle_runs"]>=100 and p["bootstrap_draws"]>=2000 and p["seed"]==42 and p["clip"] is True,"Primary probe protocol mismatch")
    return c,p

def manifest(args,ac):
    require(args.manifest is not None,"Manifest path missing")
    return Manifest(args.manifest,ac)

def run_root(ac,m,c,p):
    run_id=digest({"manifest":m.fingerprint,"extract":c,"probe":p,"code":code_hash()})[:24]
    root=ac.private/"runs"/run_id; root.mkdir(parents=True,exist_ok=True)
    return root,run_id

def context(args):
    ac=access(args); m=manifest(args,ac); c,p=config(args,ac)
    if getattr(args,"a3_early_run_id",None):
        require(args.action=="heldout" and args.team_approval is not None
                and re.fullmatch(r"[0-9a-f]{24}",args.a3_early_run_id),
                "Early A3 evaluation requires an existing locked run")
        run_id=args.a3_early_run_id
        root=ac.private/"runs"/run_id
        require(root.is_dir() and (root/"selection_lock.json").is_file(),
                "Early A3 locked run missing")
    else:
        root,run_id=run_root(ac,m,c,p)
    store=Store(ac.private/"features",m.fingerprint,c,(6,2560))
    return ac,m,c,p,root,run_id,store

def check_manifest(args):
    ac=access(args); m=manifest(args,ac)
    result={s:len(m.load(s)[0]) for s in ("train","validation")}
    print(json.dumps({"fingerprint":m.fingerprint,"canonical_manifest_sha256":m.benchmark_hash,"candidate":m.info["candidate"],"verified_counts":result,"test":"sealed; not opened"}))

def build_candidate(args):
    from .builder import build
    a=access(args)
    require(all(v is not None for v in (args.source,args.manifest,args.schema,args.subreddits,args.regex,args.key_file)),"Missing candidate builder inputs")
    require(args.source.resolve().is_relative_to(a.private.resolve()),"Raw source outside private root")
    first=build(a,args.source,args.manifest,args.schema,args.subreddits,args.regex,args.key_file)
    second=build(a,args.source,args.manifest.with_name(args.manifest.name+".repeat"),args.schema,args.subreddits,args.regex,args.key_file)
    require(first==second,"Candidate build is nondeterministic")
    print(json.dumps({"candidate_manifest_sha256":first,"repeat_hash_match":True,"status":"CANDIDATE; awaiting team sign-off"}))

def model_run(args,ctx,split=None):
    ac,m,c,p,root,run_id,store=ctx
    require(split in (None,"train","validation"),"Cannot extract held-out test with this command")
    train_meta,train_texts,_=m.load("train")
    model=FrozenQwen(c)
    smoke_file=root/"real_smoke.json"
    if not smoke_file.exists():
        atomic_json(smoke_file,real_smoke(model,train_texts))
    for s in ((split,) if split else ("train","validation")):
        meta,texts,_=m.load(s)
        errors=extract_split(model,store,meta,texts,args.shard,args.shards)
        print(json.dumps({"split":s,"shard":args.shard,"shards":args.shards,"failed_this_attempt":errors}),flush=True)
    del model; gc.collect()

def verify_features(ctx):
    _,m,_,_,_,_,store=ctx
    result={}
    for s in ("train","validation"):
        meta=m.metadata(s); a,missing,t=store.assemble(meta,allow_missing=True)
        result[s]={"requested":len(meta),"complete":len(meta)-len(missing),"failures":len(missing),"seconds":sum(r["runtime_s"] for r in t),"seconds_per_complete_author":float(np.mean([r["runtime_s"] for r in t])) if t else None,"storage_bytes":sum(store.path(r).stat().st_size for r in meta if store.get(r) is not None),"peak_allocated_bytes":max((r["peak_allocated_bytes"] for r in t),default=0),"peak_reserved_bytes":max((r["peak_reserved_bytes"] for r in t),default=0)}
    return result

def data(ctx):
    _,m,_,_,_,_,store=ctx
    mt,_,y=m.load("train"); mv,_,z=m.load("validation")
    require(set(r["user_id"] for r in mt).isdisjoint(r["user_id"] for r in mv),"Split overlap")
    train,_,_=store.assemble(mt); val,_,_=store.assemble(mv,allow_missing=True)
    return mt,mv,train,y,val,z

def write_run(root,run_id,m,c,p,stage,start,extra):
    record={"run_id":run_id,"stage":stage,"manifest_sha256":m.fingerprint,"canonical_manifest_sha256":m.benchmark_hash,"extract_config":c,"probe_config":p,"extract_sha256":digest(c),"probe_sha256":digest(p),"environment":environment(),"started_unix":start,"ended_unix":time.time(),"wall_s":time.time()-start,**extra}
    atomic_json(root/(stage+".run.json"),record)
    with (root/"run_registry.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(record,sort_keys=True,allow_nan=False)+"\n")

def fit(ctx,args):
    start=time.time()
    ac,m,c,p,root,run_id,store=ctx
    mt,mv,train,y,val,z=data(ctx)
    selection,preds,layer_preds=select(train,y,val,z,p["alphas"],clip=p["clip"])
    # Undefined correlations are represented explicitly and cannot authorize a test lock.
    means=y.mean(axis=0)
    result={"split":"validation","selection_optimism":"Six layers x thirteen alphas searched; validation is not independent evidence.","layers":{},"comparators":{},"selection":selection,"resources":verify_features(ctx)}
    ids=[r["user_id"] for r in mv]
    for layer,a in layer_preds.items():
        filled,_=impute(a,means)
        result["layers"][layer]={"metrics":evaluate(z,a,means),"intervals":intervals(z,filled,p["bootstrap_draws"],p["seed"])}
    preds["mean_constant"]=np.tile(means,(len(z),1)); preds["median_constant"]=np.tile(np.median(y,axis=0),(len(z),1))
    for name,a in preds.items():
        write_predictions(root/"validation"/(name+".csv"),ids,"validation","A3_"+name,run_id,a)
        atomic_json(root/"validation"/(name+".run.json"),{"run_id":run_id,"manifest_sha256":m.fingerprint,"canonical_manifest_sha256":m.benchmark_hash,"split":"validation","method":"A3_"+name,"extract_sha256":digest(c),"probe_sha256":digest(p),"model_revision":c["model_revision"],"tokenizer_revision":c["tokenizer_revision"],"calibrated":False})
        filled,_=impute(a,means)
        result["comparators"][name]={"metrics":evaluate(z,a,means),"intervals":intervals(z,filled,p["bootstrap_draws"],p["seed"])}
    a,_=impute(preds["selected_intermediate"],means); b,_=impute(preds["final"],means)
    result["intermediate_vs_final"]={"paired_intervals":intervals(z,a,p["bootstrap_draws"],p["seed"],other=b),"permutation":paired_permutation(z,a,b,p["permutation_draws"],p["seed"])}
    if args.gte_predictions:
        require(args.gte_predictions.resolve().is_relative_to(ac.private.resolve()),"GTE predictions outside private root")
        side=read_json(args.gte_predictions.with_suffix(".run.json"))
        require(side.get("manifest_sha256") in (m.fingerprint,m.benchmark_hash) and side.get("split")=="validation" and side.get("method")=="GTE" and bool(side.get("model_revision")),"GTE provenance mismatch")
        q=read_predictions(args.gte_predictions,ids,"validation")
        qf,_=impute(q,means)
        result["comparators"]["GTE"]={"metrics":evaluate(z,q,means),"intervals":intervals(z,qf,p["bootstrap_draws"],p["seed"]),"paired_selected_vs_gte":intervals(z,impute(preds["selected_per_trait"],means)[0],p["bootstrap_draws"],p["seed"],other=qf)}
    elif args.gte_train_features and args.gte_validation_features:
        require(all(path.resolve().is_relative_to(ac.private.resolve()) for path in (args.gte_train_features,args.gte_validation_features)),"GTE features outside private root")
        from .baseline import provisional_gte
        require(ac.approval.get("provisional_gte_adapter_approved") is True,"Provisional GTE Ridge adapter approval required")
        sel,q,side=provisional_gte(args.gte_train_features,args.gte_validation_features,mt,mv,y,z,m.benchmark_hash,p["alphas"])
        qf,_=impute(q,means)
        result["comparators"]["GTE_provisional"]={"provenance":side,"selection":sel,"metrics":evaluate(z,q,means),"intervals":intervals(z,qf,p["bootstrap_draws"],p["seed"])}
        write_predictions(root/"validation"/"GTE_provisional.csv",ids,"validation","GTE_provisional",run_id,q)
    else: result["comparators"]["GTE"]={"status":"BLOCKED: canonical predictions/model revision missing"}
    result["sensitivities"]={}
    for key in ("instrument_family","pilot_seen"):
        for group in sorted({r[key] for r in mv}):
            mask=np.array([r[key]==group for r in mv])
            if mask.sum()>=20 and group!="unknown":
                result["sensitivities"][key+":"+group]={"n":int(mask.sum()),"metrics":evaluate(z[mask],preds["selected_per_trait"][mask],means)}
    atomic_json(root/"validation_report.json",result)
    from .report import plots
    plots(result,root/"plots")
    write_run(root,run_id,m,c,p,"validation",start,{"resources":result["resources"]})
    return selection

def controls(ctx,args):
    start=time.time(); ac,m,c,p,root,run_id,store=ctx
    _,_,train,y,val,z=data(ctx)
    report=read_json(root/"validation_report.json")
    obs={name:v["metrics"]["primary"]["macro"]["pearson"] for name,v in report["comparators"].items() if "metrics" in v and name in report["selection"]["choices"]}
    checkpoint=root/"shuffle_checkpoint.json"
    previous=read_json(checkpoint) if checkpoint.exists() else []
    null=shuffle_control(train,y,val,z,p["alphas"],p["shuffle_runs"],p["seed"],obs,lambda r:atomic_json(checkpoint,r),previous)
    atomic_json(root/"A3-CS.json",null)
    if (args.random_control=="gaussian" and ac.approval.get("gaussian_proxy_approved") is not True) or (args.random_control=="random-weights" and ac.approval.get("random_weights_approved") is not True):
        print("A3-CR PENDING: explicit random-control approval required")
        return
    mt,mv,_,_,_,_=data(ctx)
    if args.random_control=="gaussian":
        require(ac.approval.get("gaussian_proxy_approved") is True,"Gaussian proxy requires explicit team approval")
        gt=gaussian_features(train.shape,p["seed"]); gv=gaussian_features(val.shape,p["seed"]+1)
        mode="Gaussian random-feature proxy; not random-weight Qwen"
    else:
        require(ac.approval.get("random_weights_approved") is True,"Random-weight Qwen approval/resource check required")
        rc={**c,"precision":args.random_precision,"random_weights":True}
        random_model=FrozenQwen(rc,random_weights=True)
        rs=Store(ac.private/"features",m.fingerprint,rc,(6,2560))
        for s in ("train","validation"):
            meta,texts,_=m.load(s); extract_split(random_model,rs,meta,texts)
        gt,_,_=rs.assemble(mt); gv,_,_=rs.assemble(mv)
        del random_model; gc.collect()
        mode="Random initialized Qwen3 same architecture, "+args.random_precision
    selection,out,_=select(gt,y,gv,z,p["alphas"])
    cr={"mode":mode,"selection":selection,"metrics":{k:evaluate(z,v,y.mean(axis=0)) for k,v in out.items()}}
    atomic_json(root/"A3-CR.json",cr)
    write_run(root,run_id,m,c,p,"controls",start,{"shuffle_runs":len(null["runs"]),"random_control":mode,"output_hashes":{k:file_hash(root/k) for k in ("A3-CS.json","A3-CR.json")}})

def precision(ctx,args):
    start=time.time(); ac,m,c,p,root,run_id,store=ctx
    require(ac.approval.get("precision_diagnostic_approved") is True,"Precision diagnostic resource approval missing")
    meta,texts,_=m.load("train")
    n=min(p["precision_authors"],len(meta),args.precision_n)
    require(n>0,"No diagnostic authors")
    primary=[]; alternate=[]; tele=[]
    for row in meta[:n]:
        record=store.get(row); require(record is not None,"Primary train feature missing")
        primary.append(record[0])
    alt={**c,"precision":args.alternate_precision}
    model=FrozenQwen(alt)
    for text in texts[:n]:
        a,t=model.extract(text); alternate.append(a); tele.append(t)
    result=precision_cosine(np.stack(primary),np.stack(alternate))
    result.update({"primary":c["precision"],"alternate":args.alternate_precision,"seconds":sum(t["runtime_s"] for t in tele),"peak_allocated_bytes":max(t["peak_allocated_bytes"] for t in tele),"peak_reserved_bytes":max(t["peak_reserved_bytes"] for t in tele)})
    atomic_json(root/"A3-Q.json",result); write_run(root,run_id,m,c,p,"precision",start,result)
    del model; gc.collect()

def lock_selection(ctx):
    ac,m,c,p,root,run_id,store=ctx
    selection=read_json(root/"validation_report.json")["selection"]
    require(all(v["pearson"] is not None for spec in selection["choices"].values() for v in spec.values()),"Undefined selection; lock denied")
    lock={"manifest_sha256":m.fingerprint,"canonical_manifest_sha256":m.benchmark_hash,"candidate":m.info["candidate"],"run_id":run_id,"code_sha256":code_hash(),"extract_sha256":digest(c),"probe_sha256":digest(p),"model_revision":c["model_revision"],"tokenizer_revision":c["tokenizer_revision"],"choices":selection["choices"],"validation_report_sha256":file_hash(root/"validation_report.json"),"fit_on":"train_only","clip":p["clip"]}
    path=root/"selection_lock.json"
    if path.exists(): require(read_json(path)==lock,"Existing selection lock differs; cannot overwrite")
    else: atomic_json(path,lock)
    print(json.dumps({"selection_lock_sha256":file_hash(path),"candidate":m.info["candidate"],"heldout":"NOT AUTHORIZED"}))

def heldout(ctx,args):
    start=time.time(); ac,m,c,p,root,run_id,store=ctx
    require(args.team_approval is not None,"Team test approval missing")
    lock_path=root/"selection_lock.json"
    lock=ac.test(m.fingerprint,lock_path,args.team_approval)
    team=read_json(args.team_approval)
    early=bool(args.a3_early_run_id)
    if early:
        require(team.get("scope")=="A3_ONLY_EARLY_HELDOUT"
                and team.get("validation_code_sha256")==lock["code_sha256"]
                and team.get("heldout_code_sha256")==code_hash()
                and team.get("locked_run_id")==run_id,
                "Early A3 approval does not bind both code revisions")
        require(run_id==digest({"manifest":m.fingerprint,"extract":c,
                                "probe":p,"code":lock["code_sha256"]})[:24],
                "Original locked run identity mismatch")
    else:
        require(team.get("scope")!="A3_ONLY_EARLY_HELDOUT"
                and lock["code_sha256"]==code_hash(),
                "Locked code mismatch")
    require(not lock["candidate"] and lock["run_id"]==run_id and lock["extract_sha256"]==digest(c) and lock["probe_sha256"]==digest(p) and lock["validation_report_sha256"]==file_hash(root/"validation_report.json"),"Locked config/report mismatch")
    require(all((root/k).is_file() for k in ("A3-CS.json","A3-CR.json","controls.run.json")),"Mandatory controls incomplete")
    control_run=read_json(root/"controls.run.json")
    require(control_run["run_id"]==run_id and all(control_run.get("output_hashes",{}).get(k)==file_hash(root/k) for k in ("A3-CS.json","A3-CR.json")),"Control provenance mismatch")
    completed=root/"heldout_complete.json"
    require(not completed.exists(),"Held-out evaluation already completed")
    # The locked training features predate the approval-only code revision.
    # Read and verify their exact old identity; write new test features under
    # the current code identity, never relabel the training features.
    train_store=Store(ac.private/"features",m.fingerprint,c,(6,2560),
                      code_identity=lock["code_sha256"]) if early else store
    mt,_,y=m.load("train")
    train,_,_=train_store.assemble(mt)
    # Fail on an incomplete training store before opening the held-out payload.
    marker=root/"heldout_started.json"
    with marker.open("x",encoding="utf-8") as f: json.dump({"lock_sha256":file_hash(lock_path),"start":start},f)
    test,texts,z=m.load("test",lock=lock_path,team=args.team_approval)
    model=FrozenQwen(c); extract_split(model,store,test,texts); del model; gc.collect()
    x,_,_=store.assemble(test,allow_missing=True)
    preds=locked_predict(train,y,x,lock["choices"],clip=p["clip"])
    mean=y.mean(axis=0); preds["mean_constant"]=np.tile(mean,(len(z),1))
    out={"split":"test","lock_sha256":file_hash(lock_path),"comparators":{},
         "authorization_scope":team.get("scope","ALL_TEAM_LOCKS_VERIFIED"),
         "all_team_locks_verified":team.get("all_team_locks_verified"),
         "validation_code_sha256":lock["code_sha256"],
         "heldout_code_sha256":code_hash(),
         "team_approval_sha256":file_hash(args.team_approval)}
    for name,a in preds.items():
        write_predictions(root/"test"/(name+".csv"),[r["user_id"] for r in test],"test","A3_"+name,run_id,a)
        atomic_json(root/"test"/(name+".run.json"),{"run_id":run_id,"manifest_sha256":m.fingerprint,"canonical_manifest_sha256":m.benchmark_hash,"split":"test","method":"A3_"+name,"selection_lock_sha256":file_hash(lock_path),"model_revision":c["model_revision"],"tokenizer_revision":c["tokenizer_revision"],"calibrated":False})
        out["comparators"][name]={"metrics":evaluate(z,a,mean),"intervals":intervals(z,impute(a,mean)[0],p["bootstrap_draws"],p["seed"])}
    a,b=(impute(preds[k],mean)[0] for k in ("selected_intermediate","final"))
    out["paired_intermediate_final"]={"intervals":intervals(z,a,p["bootstrap_draws"],p["seed"],other=b),"permutation":paired_permutation(z,a,b,p["permutation_draws"],p["seed"])}
    if args.gte_predictions:
        require(args.gte_predictions.resolve().is_relative_to(ac.private.resolve()),"GTE predictions outside private root")
        side=read_json(args.gte_predictions.with_suffix(".run.json"))
        require(side.get("manifest_sha256") in (m.fingerprint,m.benchmark_hash) and side.get("split")=="test" and side.get("method")=="GTE" and bool(side.get("model_revision")) and bool(side.get("selection_lock_sha256")),"Locked GTE test provenance mismatch")
        q=read_predictions(args.gte_predictions,[r["user_id"] for r in test],"test")
        out["comparators"]["GTE"]={"metrics":evaluate(z,q,mean),"intervals":intervals(z,impute(q,mean)[0],p["bootstrap_draws"],p["seed"])}
    else: out["comparators"]["GTE"]={"status":"PENDING: locked shared GTE predictions unavailable"}
    atomic_json(root/"heldout_report.json",out); write_run(root,run_id,m,c,p,"heldout",start,{"coverage":out["comparators"]["selected_per_trait"]["metrics"]["coverage"]})
    atomic_json(completed,{"report_sha256":file_hash(root/"heldout_report.json")})

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",default="prepare",choices=["prepare","environment-check","config-hashes","manifest-check","submission-check","build-candidate","partition-manifest","partition-team-manifest","smoke","extract","verify-features","fit","controls","precision","lock","run","heldout"])
    for flag in ("private-root","approval","manifest","source","schema","subreddits","regex","key-file","gte-predictions","team-approval","source-hashes","gte-train-features","gte-validation-features"):
        parser.add_argument("--"+flag,type=Path)
    parser.add_argument("--authorize",default="")
    parser.add_argument("--a3-early-run-id",default=None)
    parser.add_argument("--config",type=Path,default=Path("configs/probing/extract_qwen4b.yaml"))
    parser.add_argument("--probe-config",type=Path,default=Path("configs/probing/probe.yaml"))
    parser.add_argument("--state",type=Path,default=Path("readiness.json"))
    parser.add_argument("--software-tests",action="store_true")
    parser.add_argument("--split",choices=["train","validation"],default="train")
    parser.add_argument("--shard",type=int,default=0); parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--random-control",choices=["random-weights","gaussian"],default="random-weights")
    parser.add_argument("--random-precision",choices=["fp16","fp32"],default="fp16")
    parser.add_argument("--alternate-precision",choices=["fp16","fp32"],default="fp16")
    parser.add_argument("--precision-n",type=int,default=50)
    args=parser.parse_args(argv)
    try:
        if args.action=="prepare": return prepare(args)
        if args.action=="environment-check": print(json.dumps(environment(),indent=2)); return 0
        if args.action=="config-hashes": print(json.dumps({"extract_config_sha256":digest(yaml_config(args.config)),"probe_config_sha256":digest(yaml_config(args.probe_config))})); return 0
        if args.action=="manifest-check": check_manifest(args); return 0
        if args.action=="submission-check":
            config(args,access(args)); check_manifest(args); return 0
        if args.action=="build-candidate": build_candidate(args); return 0
        if args.action=="partition-team-manifest":
            from .adapter import partition_team_manifest
            require(args.source is not None and args.manifest is not None, "Missing team manifest paths")
            a=access(args)
            fp=partition_team_manifest(a,args.source,args.manifest,a.approval.get("canonical_manifest_sha256"))
            print(json.dumps({"canonical_manifest_sha256":a.approval["canonical_manifest_sha256"],"derived_manifest_sha256":fp,"status":"Awaiting team projection hash approval"})); return 0
        if args.action=="partition-manifest":
            from .adapter import partition_combined
            require(all(v is not None for v in (args.source,args.manifest,args.source_hashes)), "Missing combined manifest adapter inputs")
            a=access(args)
            fingerprint=partition_combined(a,args.source,args.manifest,read_json(args.source_hashes),verified_reference=a.approval.get("canonical_manifest_reference",""))
            print(json.dumps({"derived_manifest_sha256":fingerprint,"status":"Awaiting team hash approval"})); return 0
        ctx=context(args)
        if args.action=="smoke":
            _,m,c,_,root,_,_=ctx; _,texts,_=m.load("train"); atomic_json(root/"real_smoke.json",real_smoke(FrozenQwen(c),texts))
        elif args.action=="extract": model_run(args,ctx,args.split)
        elif args.action=="verify-features": print(json.dumps(verify_features(ctx),indent=2))
        elif args.action=="fit": fit(ctx,args)
        elif args.action=="controls": controls(ctx,args)
        elif args.action=="precision": precision(ctx,args)
        elif args.action=="lock": lock_selection(ctx)
        elif args.action=="heldout": heldout(ctx,args)
        elif args.action=="run":
            model_run(args,ctx); fit(ctx,args)
            controls(ctx,args)
            if os.environ.get("TS_PRECISION_DIAGNOSTIC")=="1": precision(ctx,args)
            else: print("A3-Q PENDING: optional precision diagnostic not requested")
            lock_selection(ctx)
        return 0
    except (ContractError,FileNotFoundError,ImportError) as e:
        print("BLOCKED: "+(str(e) if isinstance(e,ContractError) else type(e).__name__),file=sys.stderr); return 2

if __name__=="__main__":
    raise SystemExit(main())
