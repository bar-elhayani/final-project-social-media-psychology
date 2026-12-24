import json
from pathlib import Path
import zipfile
import numpy as np
import pytest
from src.probing.manifest import *
from src.probing.builder import *
from src.probing.gates import Access

def test_manifest_valid_and_sealed(manifest_fixture):
    m=Manifest(manifest_fixture,fixture=True)
    mt,txt,y=m.load("train")
    mv,_,z=m.load("validation")
    assert len(mt)==len(txt)==len(y)==8 and y.shape==(8,5)
    assert {r["user_id"] for r in mt}.isdisjoint(r["user_id"] for r in mv)
    # Test path intentionally destroyed: validation still works, no test content opened.
    (manifest_fixture/"test"/"texts.jsonl").unlink()
    m.load("validation")
    with pytest.raises(ContractError,match="Held-out"):m.load("test")
def test_changed_hash(manifest_fixture):
    m=Manifest(manifest_fixture,fixture=True)
    (manifest_fixture/"train"/"labels.csv").write_text("changed")
    with pytest.raises(ContractError):m.load("train")
def test_fixture_not_real(manifest_fixture):
    with pytest.raises(ContractError):Manifest(manifest_fixture)
def test_duplicate_ids(manifest_fixture):
    p=manifest_fixture/"manifest.csv"; a=list(rows(p)); a[1]["user_id"]=a[0]["user_id"]; write_csv(p,FIELDS,a)
    seal(manifest_fixture,True,{"fixture":True})
    with pytest.raises(ContractError):Manifest(manifest_fixture,fixture=True)
def test_exact_reuse_cross_author(manifest_fixture):
    p=manifest_fixture/"train"/"texts.jsonl"; rs=[json.loads(x) for x in p.read_text().splitlines()]
    rs[1]["comments"]=rs[0]["comments"]
    p.write_text("".join(json.dumps(r)+"\n" for r in rs))
    m=list(rows(manifest_fixture/"manifest.csv")); m[1]["text_sha256"]=m[0]["text_sha256"]
    write_csv(manifest_fixture/"manifest.csv",FIELDS,m); seal(manifest_fixture,True,{"fixture":True})
    with pytest.raises(ContractError,match="Cross-author"):Manifest(manifest_fixture,fixture=True).load("train")
def test_sampling_limits():
    a=[" ".join([f"x{i}"]+["word"]*99) for i in range(11)]
    assert choose_comments(a,"u")==choose_comments(a,"u")
    assert sum(len(x.split()) for x in choose_comments(a,"u"))==1000
    assert choose_comments(a[:9],"u")==[]
    assert choose_comments(["x "*1101],"u")==[]
def test_stratification_rare_reproducible():
    x=[{"instrument_family":"rare" if i<2 else "usual","label_type":"test","scores":[i]*5} for i in range(40)]
    a=split_users(x,candidates=10)
    assert a==split_users(x,candidates=10)
    assert [a.count(s) for s in SPLITS]==[28,6,6]
def test_filtering():
    schema={"comments":{"lang":"lang","subreddit":"sub"}}
    r={"lang":"en","sub":"normal"}
    f=lambda t:filter_reason(t,r,"testuser",schema,{"personality"},re.compile("MBTI score",re.I))
    assert f("a normal story about feeling happy")==None
    assert f("my openness score is 90% today")=="disclosure"
    assert f("visit bigfive-test.com to get tested today")=="disclosure"
    assert f("today I talked with u/testuser again")=="self_username"
    assert f("[deleted]")=="removed_or_short"
def test_zip_traversal(tmp_path):
    with zipfile.ZipFile(tmp_path/"a.zip","w") as z:
        z.writestr("../author_profiles.csv","data")
    with pytest.raises(ContractError):source_csv(tmp_path,"a.zip","author_profiles.csv",tmp_path/"out")
def test_candidate_builder_fixture(tmp_path):
    source=tmp_path/"synthetic_source";source.mkdir()
    schema={"schema_verified":True,"verification_reference":"test fixture only","label_scale":"0-100","neuroticism_direction":"higher_is_neuroticism","profiles":{"author":"author","instrument_family":"instrument","label_type":"type",**{t:t for t in TRAITS}},"comments":{"author":"author","text":"body","lang":"lang","subreddit":"sub","chronology":"date","comment_id":"id"}}
    atomic_json(tmp_path/"schema.json",schema); atomic_json(tmp_path/"sub.json",["personality"]); (tmp_path/"regex.txt").write_text("MBTI score"); (tmp_path/"key").write_bytes(b"X"*32)
    profiles=[]; comments=[]
    for i in range(14):
        author=f"syntheticuser{i}"
        profiles.append({"author":author,"instrument":"test","type":"score",**{t:float(i) for t in TRAITS}})
        for k in range(11):
            comments.append({"author":author,"body":" ".join([f"unique{i}-{k}"]+["word"]*99),"lang":"en","sub":"normal","date":str(k).zfill(3),"id":str(k)})
    write_csv(source/"author_profiles.csv",profiles[0].keys(),profiles)
    write_csv(source/"all_comments_since_2015.csv",comments[0].keys(),comments)
    args=(tmp_path/"schema.json",tmp_path/"sub.json",tmp_path/"regex.txt",tmp_path/"key")
    a=build(None,source,tmp_path/"candidate1",*args,candidate_count=5,fixture=True)
    b=build(None,source,tmp_path/"candidate2",*args,candidate_count=5,fixture=True)
    assert a==b
    m=Manifest(tmp_path/"candidate1",fixture=True); assert len(m.load("train")[0])==9

def test_approval_gate(tmp_path):
    approval={"private_root":str(tmp_path),"private_processing_approved":True,"approved_by":"fixture","approval_reference":"fixture","frozen_manifest_sha256":"m"}
    with pytest.raises(ContractError):Access(tmp_path,approval,"PREPARE")
    a=Access(tmp_path,approval,RESEARCH_COMMAND)
    with pytest.raises(ContractError):a.test("m",tmp_path/"lock",tmp_path/"team")
    atomic_json(tmp_path/"lock",{"manifest_sha256":"m"})
    atomic_json(tmp_path/"team",{"frozen_manifest_sha256":"m","selection_lock_sha256":file_hash(tmp_path/"lock"),"all_team_locks_verified":True,"heldout_evaluation_authorized":False,"approval_reference":"fixture","approved_by":"fixture"})
    with pytest.raises(ContractError):a.test("m",tmp_path/"lock",tmp_path/"team")


def test_a3_early_scope_does_not_attest_team_lock(tmp_path):
    approval={"private_root":str(tmp_path),"private_processing_approved":True,
              "approved_by":"fixture","approval_reference":"fixture","frozen_manifest_sha256":"m"}
    a=Access(tmp_path,approval,RESEARCH_COMMAND)
    lock=tmp_path/"lock"; team=tmp_path/"team"
    atomic_json(lock,{"manifest_sha256":"m"})
    decision={"frozen_manifest_sha256":"m","selection_lock_sha256":file_hash(lock),
              "all_team_locks_verified":False,"heldout_evaluation_authorized":True,
              "approved_by":"fixture","approval_reference":"fixture",
              "scope":"A3_ONLY_EARLY_HELDOUT","a3_lock_verified":True,
              "a1_selection_pending":True,"protocol_deviation_acknowledged":True}
    atomic_json(team,decision)
    assert a.test("m",lock,team)["manifest_sha256"]=="m"
    for field in ("protocol_deviation_acknowledged","a3_lock_verified","a1_selection_pending",
                  "heldout_evaluation_authorized"):
        atomic_json(team,{**decision,field:False})
        with pytest.raises(ContractError): a.test("m",lock,team)
    atomic_json(team,{**decision,"scope":"unexpected"})
    with pytest.raises(ContractError): a.test("m",lock,team)
