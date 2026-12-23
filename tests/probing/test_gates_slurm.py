from src.probing.slurm import main,plan
from src.probing.privacy_guard import denied
from src.probing.__main__ import main as cli

def test_slurm_dry_run_and_gate():
    commands=plan({"TS_SHARDS":"3"})
    assert "--array=0-2" in commands[0]
    assert "--dependency=afterok:TRAIN_JOB" in commands[1]
    assert "--dependency=afterok:VAL_JOB" in commands[2]
    assert main([],env={})==0
    assert main(["--submit"],env={})==2

def test_staged_guard():
    assert denied("data/pandora/raw.csv")
    assert denied("secret.key")
    assert denied("outputs/user_predictions.jsonl")
    assert not denied("src/probing/probe.py")
    assert not denied("configs/probing/approval.template.json")

def test_real_cli_subcommands_are_gated():
    for action in ("build-candidate","manifest-check","partition-manifest","partition-team-manifest","smoke","fit","verify-features","controls","precision","lock","heldout"):
        assert cli([action])==2
