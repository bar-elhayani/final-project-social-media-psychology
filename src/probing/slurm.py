"""Cross-platform Slurm plan: dry run by default, never submits in PREPARE."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from .util import RESEARCH_COMMAND,require,ContractError

def plan(env):
    shards=int(env.get("TS_SHARDS","4")); require(shards>0,"Invalid shards")
    res=["--partition="+env.get("TS_PARTITION","APPROVED_PARTITION"),"--account="+env.get("TS_ACCOUNT","APPROVED_ACCOUNT"),"--gres="+env.get("TS_GRES","gpu:1"),"--mem="+env.get("TS_MEM","32G"),"--time="+env.get("TS_TIME","08:00:00"),"--output="+str(PurePosixPath(env.get("TS_PRIVATE","/approved/private/traitscope"))/"logs"/"%x-%A_%a.out")]
    base=["sbatch","--parsable",*res]
    array=["--array=0-"+str(shards-1)]
    train=[*base,*array,f"--export=ALL,TS_SPLIT=train,TS_SHARDS={shards}","cluster/probing/extract_array.sbatch"]
    val=[*base,*array,"--dependency=afterok:TRAIN_JOB",f"--export=ALL,TS_SPLIT=validation,TS_SHARDS={shards}","cluster/probing/extract_array.sbatch"]
    fit=[*base,"--dependency=afterok:VAL_JOB","cluster/probing/fit_controls.sbatch"]
    return [train,val,fit]

def main(argv=None,env=None):
    env=os.environ if env is None else env
    p=argparse.ArgumentParser();p.add_argument("--submit",action="store_true");args=p.parse_args(argv)
    commands=plan(env)
    if not args.submit:
        print(json.dumps({"mode":"DRY RUN; no submission","commands":commands},indent=2));return 0
    try:
        require(env.get("TS_AUTHORIZATION")==RESEARCH_COMMAND,"Explicit real authorization required")
        require(all(env.get(k) for k in ("TS_PARTITION","TS_ACCOUNT","TS_PRIVATE","TS_MANIFEST","TS_APPROVAL","TS_CONFIG")),"Approved cluster configuration missing")
        common=["--authorize",env["TS_AUTHORIZATION"],"--private-root",env["TS_PRIVATE"],"--manifest",env["TS_MANIFEST"],"--approval",env["TS_APPROVAL"],"--config",env["TS_CONFIG"]]
        python=env.get("TS_PYTHON",sys.executable)
        subprocess.run([python,"-m","src.probing","manifest-check",*common],check=True)
        Path(env["TS_PRIVATE"],"logs").mkdir(parents=True,exist_ok=True)
        ids=[]
        for c in commands:
            c=[s.replace("TRAIN_JOB",ids[0] if ids else "TRAIN_JOB").replace("VAL_JOB",ids[1] if len(ids)>1 else "VAL_JOB") for s in c]
            job=subprocess.check_output(c,text=True,env=dict(env)).strip().split(";")[0]
            ids.append(job)
        print(json.dumps({"submitted":ids}));return 0
    except ContractError as e:
        print("BLOCKED: "+str(e),file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
