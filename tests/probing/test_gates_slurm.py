from src.probing.slurm import main,plan
from src.probing.privacy_guard import denied
from src.probing.__main__ import main as cli
import src.probing.slurm as scheduler

def test_slurm_dry_run_and_gate():
    commands=plan({"TS_SHARDS":"3"})
    assert commands[0][-1]=="cluster/probing/smoke.sbatch"
    assert "--array=0-2" in commands[1]
    assert "--dependency=afterok:SMOKE_JOB" in commands[1]
    assert "--dependency=afterok:TRAIN_JOB" in commands[2]
    assert "--dependency=afterok:VAL_JOB" in commands[3]
    assert main([],env={})==0
    assert main(["--submit"],env={})==2

def test_bar_defaults_and_parallel_limit():
    commands=plan({"TS_PARTITION":"main","TS_GPU_TYPE":"fixture_gpu","TS_SHARDS":"4","TS_MAX_PARALLEL":"1"})
    assert "--gpus=fixture_gpu:1" in commands[0]
    assert "--partition=main" in commands[0]
    assert all(not any(s.startswith("--account=") for s in c) for c in commands)
    assert "--array=0-3%1" in commands[1]
    assert "--time=01:00:00" in commands[0] and "--time=08:00:00" in commands[3]
    assert "--account=fixture" in plan({"TS_ACCOUNT":"fixture","TS_GRES":"gpu:1"})[0]
    assert main([],env={"TS_GPU_TYPE":"x","TS_GRES":"gpu:1"})==2

def test_slurm_submit_is_mocked_and_checks_all_dependencies(tmp_path,monkeypatch):
    # No real sbatch: record commands and return fabricated job IDs.
    submitted=[]; preflight=[]
    def fake_run(cmd,**kwargs): preflight.append(cmd)
    def fake_output(cmd,**kwargs):
        submitted.append(cmd); return str(100+len(submitted))+";fixture\n"
    monkeypatch.setattr(scheduler.subprocess,"run",fake_run)
    monkeypatch.setattr(scheduler.subprocess,"check_output",fake_output)
    env={"TS_PARTITION":"main","TS_PRIVATE":str(tmp_path),"TS_MANIFEST":"fixture",
         "TS_APPROVAL":"fixture","TS_CONFIG":"fixture","TS_PROBE_CONFIG":"fixture_probe"}
    assert main(["--submit"],env=env)==2 and not submitted and not preflight
    env["TS_AUTHORIZATION"]="RUN REAL EXPERIMENTS"
    assert main(["--submit"],env=env)==0
    assert len(preflight)==1 and "submission-check" in preflight[0] and "fixture_probe" in preflight[0]
    assert len(submitted)==4
    assert "--dependency=afterok:101" in submitted[1]
    assert "--dependency=afterok:102" in submitted[2]
    assert "--dependency=afterok:103" in submitted[3]
    assert all("heldout" not in str(cmd) for cmd in submitted)

def test_preflight_failure_never_submits(tmp_path,monkeypatch):
    def fail(cmd,**kwargs): raise scheduler.subprocess.CalledProcessError(2,cmd)
    def never(*args,**kwargs): raise AssertionError("sbatch must not be called")
    monkeypatch.setattr(scheduler.subprocess,"run",fail)
    monkeypatch.setattr(scheduler.subprocess,"check_output",never)
    env={"TS_AUTHORIZATION":"RUN REAL EXPERIMENTS","TS_PARTITION":"main","TS_PRIVATE":str(tmp_path),
        "TS_MANIFEST":"fixture","TS_APPROVAL":"fixture","TS_CONFIG":"fixture"}
    assert main(["--submit"],env=env)==2

def test_staged_guard():
    assert denied("data/pandora/raw.csv")
    assert denied("secret.key")
    assert denied("outputs/user_predictions.jsonl")
    assert not denied("src/probing/probe.py")
    assert not denied("configs/probing/approval.template.json")

def test_real_cli_subcommands_are_gated():
    for action in ("build-candidate","manifest-check","submission-check","partition-manifest","partition-team-manifest","smoke","fit","verify-features","controls","precision","lock","heldout"):
        assert cli([action])==2
