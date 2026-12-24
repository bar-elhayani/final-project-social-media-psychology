"""Recover the specific failed A3 attempt before any model inference; preserve audit."""
import json
import os
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.probing.util import atomic_json,code_hash,digest,file_hash,read_json,require,yaml_config
from src.probing.gates import Access
from src.probing.manifest import Manifest
from src.probing.store import Store

FAILED_JOB="25855879"
OLD="f256fc2033a9ed24ac5a80dcaac43e419260d4f3e1de2a1d97d549964e5bbc95"
FAILED_CODE="1d2ebaece0dca35017d299d2d1b6649cb945e2c5740febeb716daecdcf97004b"
FIXED="95a14c54c32e670347664c25fa30a77f65379c25aecddea97a6c899370250007"
LOCK="6156678eadf6879acf55b35b6c43073a2e5810543a833f3a4d4b6d9b12a81a57"

def main():
    os.umask(0o077)
    require(sys.argv[1:]==["--recover-failed-25855879"],"Explicit recovery decision required")
    require(code_hash()==FIXED,"Unexpected repaired code hash")
    private=Path(os.environ["TS_PRIVATE"]).resolve()
    prior=private/"a3-early-approval.json"
    ap=read_json(prior)
    require(ap["scope"]=="A3_ONLY_EARLY_HELDOUT" and ap["all_team_locks_verified"] is False
            and ap["heldout_code_sha256"]==FAILED_CODE and ap["validation_code_sha256"]==OLD
            and ap["selection_lock_sha256"]==LOCK,"Previous approval mismatch")
    root=private/"runs"/ap["locked_run_id"]; lock_path=root/"selection_lock.json"
    marker=root/"heldout_started.json"; lock=read_json(lock_path)
    require(file_hash(lock_path)==LOCK and lock["code_sha256"]==OLD and lock["run_id"]==root.name
            and lock["validation_report_sha256"]==file_hash(root/"validation_report.json"),
            "Locked validation evidence changed")
    require(marker.is_file() and read_json(marker)["lock_sha256"]==LOCK,"Original start marker missing")
    require(not any((root/k).exists() for k in ("heldout_report.json","heldout_complete.json","heldout.run.json","test")),
            "A prior held-out output exists; stop for review")
    status=subprocess.check_output(["sacct","-j",FAILED_JOB,"--format=JobIDRaw,State,ExitCode","--noheader","--parsable2"],text=True)
    require(any(line.strip().split("|")[:3]==[FAILED_JOB,"FAILED","2:0"] for line in status.splitlines()),
            "Prior job failure not verified")
    log=(private/"logs"/f"traitscope-a3-test-{FAILED_JOB}.out").read_text()
    require("BLOCKED: Incomplete feature store" in log and "Loading checkpoint shards" not in log
            and "A3_EARLY_HELDOUT_COMPLETED" not in log,"Previous failure stage not verified")
    ac=Access(private,read_json(Path(os.environ["TS_APPROVAL"])),os.environ["TS_AUTHORIZATION"])
    m=Manifest(Path(os.environ["TS_MANIFEST"]),ac); c=yaml_config(Path(os.environ["TS_CONFIG"]))
    require(m.fingerprint==lock["manifest_sha256"] and digest(c)==lock["extract_sha256"],
            "Manifest or extraction config changed")
    old=Store(private/"features",m.fingerprint,c,(6,2560),code_identity=OLD)
    train=m.metadata("train")
    require(len(train)==800 and all(old.get(r) is not None for r in train),"Original Train features incomplete")
    test=m.metadata("test")
    require(len(test)==171,"Test roster changed")
    for rev in (OLD,FAILED_CODE,FIXED):
        store=Store(private/"features",m.fingerprint,c,(6,2560),code_identity=rev)
        require(not any(store.path(r).exists() for r in test),"Existing test feature; stop for review")
    previous=prior.with_name("a3-early-approval.failed-25855879.json")
    archived=marker.with_name("heldout_started.failed-25855879.json")
    require(not previous.exists() and not archived.exists(),"Recovery archive already exists")
    # Preserve the original approval and start marker. Failed job loaded the
    # test payload internally, but produced no model inference or test output.
    decision={**ap,"heldout_code_sha256":FIXED,"recovery_job":FAILED_JOB,
              "previous_approval_sha256":file_hash(prior),"previous_start_marker_sha256":file_hash(marker),
              "recovery_reason":"Incomplete feature store before model loading; no predictions/metrics. Reuse original locked Train feature identity."}
    atomic_json(previous,ap)
    atomic_json(prior,decision)
    os.rename(marker,archived)
    print(json.dumps({"recovery":"verified; original 800 Train features intact",
                      "failed_job":FAILED_JOB,"test_features_present":0,"lock_unchanged":True,
                      "old_start_marker_archived":True,"ready_to_submit":True}))

if __name__=="__main__":
    main()
