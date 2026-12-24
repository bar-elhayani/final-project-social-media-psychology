"""Record an explicitly authorized A3-only early held-out run; no test payload is read."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.probing.util import atomic_json, code_hash, digest, file_hash, read_json, require

OLD_CODE="f256fc2033a9ed24ac5a80dcaac43e419260d4f3e1de2a1d97d549964e5bbc95"
NEW_CODE="1d2ebaece0dca35017d299d2d1b6649cb945e2c5740febeb716daecdcf97004b"
LOCK="6156678eadf6879acf55b35b6c43073a2e5810543a833f3a4d4b6d9b12a81a57"
PROJECTION="3e9a3724d0988c3cc0344f814c7120051cdfb53a9d86095fe5dd5f68e23545ab"
CANONICAL="2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962"

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-a3-only-before-a1-lock",action="store_true",required=True)
    p.add_argument("--approved-by",required=True)
    p.add_argument("--approval-reference",required=True)
    a=p.parse_args()
    require(bool(a.approved_by.strip()) and bool(a.approval_reference.strip()),"Approval provenance required")
    private=Path(os.environ["TS_PRIVATE"]).resolve()
    approval=read_json(Path(os.environ["TS_APPROVAL"]))
    require(code_hash()==NEW_CODE,"Unexpected held-out code revision")
    matches=[x for x in (private/"runs").glob("*/selection_lock.json") if file_hash(x)==LOCK]
    require(len(matches)==1,"Exact A3 validation selection lock not found")
    path=matches[0]; root=path.parent; lock=read_json(path)
    require(lock["code_sha256"]==OLD_CODE and lock["manifest_sha256"]==PROJECTION
            and lock["canonical_manifest_sha256"]==CANONICAL and not lock["candidate"]
            and lock["run_id"]==root.name,"Original lock identity mismatch")
    require(approval["frozen_manifest_sha256"]==PROJECTION and approval["canonical_manifest_sha256"]==CANONICAL
            and approval["extract_config_sha256"]==lock["extract_sha256"] and
            approval["probe_config_sha256"]==lock["probe_sha256"],"Approved manifest/config mismatch")
    require(lock["validation_report_sha256"]==file_hash(root/"validation_report.json"),"Validation report changed")
    controls=read_json(root/"controls.run.json")
    require(controls["run_id"]==root.name and controls["shuffle_runs"]==100
            and all(controls["output_hashes"][k]==file_hash(root/k) for k in ("A3-CS.json","A3-CR.json")),
            "Mandatory control records invalid")
    require(not any((root/k).exists() for k in ("heldout_started.json","heldout_complete.json")),
            "Held-out already started or completed")
    decision={"scope":"A3_ONLY_EARLY_HELDOUT","all_team_locks_verified":False,
              "a3_lock_verified":True,"a1_selection_pending":True,
              "protocol_deviation_acknowledged":True,"heldout_evaluation_authorized":True,
              "frozen_manifest_sha256":PROJECTION,"selection_lock_sha256":LOCK,
              "validation_code_sha256":OLD_CODE,"heldout_code_sha256":NEW_CODE,
              "locked_run_id":root.name,"approved_by":a.approved_by,"approval_reference":a.approval_reference}
    out=private/"a3-early-approval.json"
    if out.exists():
        require(read_json(out)==decision,"Existing approval differs; review instead of replacing")
    else:
        atomic_json(out,decision)
    print(json.dumps({"scope":decision["scope"],"locked_run_id":root.name,
                      "all_team_locks_verified":False,"heldout_authorized":True}))

if __name__=="__main__":
    main()
