"""Cross-platform Slurm plan: dry run by default, never submits in PREPARE."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from .util import RESEARCH_COMMAND,require,ContractError

def plan(env):
    shards=int(env.get("TS_SHARDS","1")); parallel=int(env.get("TS_MAX_PARALLEL",str(shards)))
    require(shards>0 and 0<parallel<=shards,"Invalid shard count or parallel cap")
    threads=int(env.get("TS_CPU_THREADS","4")); require(threads>0,"Invalid CPU allocation")
    # Bar used the BGU default account and --gpus=GPUTYPE:1. Retain explicit
    # --gres/--account overrides for other approved allocations.
    gpu=env.get("TS_GPU_TYPE","")
    gres=env.get("TS_GRES","")
    require(not (gpu and gres),"Choose TS_GPU_TYPE or TS_GRES, not both")
    gpu_arg="--gres="+gres if gres else "--gpus="+(gpu+":1" if gpu else "1")
    res=["--partition="+env.get("TS_PARTITION","APPROVED_PARTITION"),gpu_arg,
         "--cpus-per-task="+str(threads),"--mem="+env.get("TS_MEM","32G"),
         "--output="+str(PurePosixPath(env.get("TS_PRIVATE","/approved/private/traitscope"))/"logs"/"%x-%A_%a.out")]
    if env.get("TS_ACCOUNT"): res.append("--account="+env["TS_ACCOUNT"])
    def base(stage,default):
        return ["sbatch","--parsable",*res,"--time="+env.get(f"TS_{stage}_TIME",env.get("TS_TIME",default))]
    array=["--array=0-"+str(shards-1)+(f"%{parallel}" if parallel<shards else "")]
    smoke=[*base("SMOKE","01:00:00"),"cluster/probing/smoke.sbatch"]
    train=[*base("EXTRACT","03:00:00"),*array,"--dependency=afterok:SMOKE_JOB",f"--export=ALL,TS_SPLIT=train,TS_SHARDS={shards}","cluster/probing/extract_array.sbatch"]
    val=[*base("EXTRACT","03:00:00"),*array,"--dependency=afterok:TRAIN_JOB",f"--export=ALL,TS_SPLIT=validation,TS_SHARDS={shards}","cluster/probing/extract_array.sbatch"]
    fit=[*base("FIT","08:00:00"),"--dependency=afterok:VAL_JOB","cluster/probing/fit_controls.sbatch"]
    return [smoke,train,val,fit]

def main(argv=None,env=None):
    env=os.environ if env is None else env
    p=argparse.ArgumentParser();p.add_argument("--submit",action="store_true");args=p.parse_args(argv)
    try:
        commands=plan(env)
        if not args.submit:
            print(json.dumps({"mode":"DRY RUN; no submission","commands":commands},indent=2));return 0
        require(env.get("TS_AUTHORIZATION")==RESEARCH_COMMAND,"Explicit real authorization required")
        require(all(env.get(k) for k in ("TS_PARTITION","TS_PRIVATE","TS_MANIFEST","TS_APPROVAL","TS_CONFIG")),"Approved cluster configuration missing")
        common=["--authorize",env["TS_AUTHORIZATION"],"--private-root",env["TS_PRIVATE"],"--manifest",env["TS_MANIFEST"],"--approval",env["TS_APPROVAL"],"--config",env["TS_CONFIG"]]
        if env.get("TS_PROBE_CONFIG"): common.extend(["--probe-config",env["TS_PROBE_CONFIG"]])
        python=env.get("TS_PYTHON",sys.executable)
        subprocess.run([python,"-m","src.probing","submission-check",*common],check=True,env=dict(env))
        Path(env["TS_PRIVATE"],"logs").mkdir(parents=True,exist_ok=True)
        ids=[]
        for c in commands:
            for placeholder,job_id in zip(("SMOKE_JOB","TRAIN_JOB","VAL_JOB"),ids):
                c=[s.replace(placeholder,job_id) for s in c]
            job=subprocess.check_output(c,text=True,env=dict(env)).strip().split(";")[0]
            require(job.isdigit(),"Invalid Slurm job ID; inspect scheduler before retry")
            ids.append(job)
            print(json.dumps({"submitted_stage":("smoke","train","validation","fit_controls")[len(ids)-1],"job_id":job}),flush=True)
        print(json.dumps({"submitted":ids}));return 0
    except (ContractError,ValueError,subprocess.CalledProcessError) as e:
        print("BLOCKED: "+str(e),file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
