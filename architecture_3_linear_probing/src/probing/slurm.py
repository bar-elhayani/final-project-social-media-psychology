"""Cross-platform Slurm plan: dry run by default, never submits in PREPARE."""
import argparse
import json
import os
import re
from pathlib import Path, PurePosixPath
import subprocess
import sys
from .util import RESEARCH_COMMAND,require,ContractError

def plan(env):
    # One long-enough allocation avoids queue gaps and repeated setup.
    # Four hours is a performance target, NOT an early-stop timeout.
    wall=env.get("TS_JOB_TIME","08:00:00")
    require(re.fullmatch(r"[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]",wall) and any(int(x) for x in wall.split(":")),"Invalid Slurm wall-time request")
    require(int(env.get("TS_SHARDS","1"))==1 and int(env.get("TS_MAX_PARALLEL","1"))==1,
            "Fast single-allocation mode requires one sequential GPU job")
    threads=int(env.get("TS_CPU_THREADS","4")); require(threads>0,"Invalid CPU allocation")
    # Bar used the BGU default account and --gpus=GPUTYPE:1. Retain explicit
    # --gres/--account overrides for other approved allocations.
    gpu=env.get("TS_GPU_TYPE","")
    gres=env.get("TS_GRES","")
    require(not (gpu and gres),"Choose TS_GPU_TYPE or TS_GRES, not both")
    gpu_arg="--gres="+gres if gres else "--gpus="+(gpu+":1" if gpu else "1")
    res=["--partition="+env.get("TS_PARTITION","APPROVED_PARTITION"),gpu_arg,
         "--cpus-per-task="+str(threads),"--mem="+env.get("TS_MEM","32G"),
         "--output="+str(PurePosixPath(env.get("TS_PRIVATE","/approved/private/traitscope"))/"logs"/"%x-%j.out")]
    if env.get("TS_ACCOUNT"): res.append("--account="+env["TS_ACCOUNT"])
    return [["sbatch","--parsable",*res,"--time="+wall,
             "--export=ALL","cluster/probing/fast_run.sbatch"]]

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
        job=subprocess.check_output(commands[0],text=True,env=dict(env)).strip().split(";")[0]
        require(job.isdigit(),"Invalid Slurm job ID; inspect scheduler before retry")
        print(json.dumps({"submitted_stage":"train_validation_controls","submitted":[job],"wall_time_request":env.get("TS_JOB_TIME","08:00:00"),"four_hour_target":"no artificial timeout"}),flush=True);return 0
    except (ContractError,ValueError,subprocess.CalledProcessError) as e:
        print("BLOCKED: "+str(e),file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
