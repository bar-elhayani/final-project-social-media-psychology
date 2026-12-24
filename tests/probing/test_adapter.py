from pathlib import Path
import json
import numpy as np
import pytest
from src.probing.adapter import partition_combined, partition_team_manifest
from src.probing.gates import Access
from src.probing.manifest import write_csv,rows,Manifest
from src.probing.util import *

def test_adapter_steward_only(manifest_fixture,tmp_path):
    source=tmp_path/"combined";source.mkdir()
    (source/"manifest.csv").write_bytes((manifest_fixture/"manifest.csv").read_bytes())
    labs=[]; texts=[]
    for split in SPLITS:
        labs.extend(rows(manifest_fixture/split/"labels.csv"))
        texts.extend((manifest_fixture/split/"texts.jsonl").read_text().splitlines())
    write_csv(source/"labels.csv",("user_id",*TRAITS),labs)
    (source/"texts.jsonl").write_text("\n".join(texts)+"\n")
    hashes={n:file_hash(source/n) for n in ("manifest.csv","texts.jsonl","labels.csv")}
    a={"private_root":str(tmp_path),"private_processing_approved":True,"approved_by":"fixture","approval_reference":"fixture"}
    with pytest.raises(ContractError):
        partition_combined(Access(tmp_path,a,RESEARCH_COMMAND),source,tmp_path/"out",hashes,verified_reference="fixture")
    a["manifest_steward_partition_authorized"]=True
    # In test-only fixture: validate the adapter's transformation, not real access.
    result=partition_combined(Access(tmp_path,a,RESEARCH_COMMAND),source,tmp_path/"out",hashes,verified_reference="fixture")
    assert len(result)==64
    assert list(rows(tmp_path/"out"/"train"/"labels.csv"))==list(rows(manifest_fixture/"train"/"labels.csv"))

def test_team_contract_projection_preserves_ids_order_and_whitespace(tmp_path):
    # Entirely fabricated contract test, not actual PANDORA or approval.
    from src.benchmark.contract import BenchmarkRecord, write_manifest
    records = []
    for i, s in enumerate(SPLITS):
        comments = tuple(("fixture%d-%d   " % (i, k)) + " ".join(["dummy"] * 99)
                         for k in range(10))
        records.append(BenchmarkRecord("u_"+f"{i+1:032x}",s,comments,(1,2,3,4,5)))
    src = tmp_path/"fixture_source"
    m = write_manifest(src, records, manifest_id="FIXTURE", manifest_version="1",
        status="approved", dataset={"name":"PANDORA","version":"FIXTURE",
        "sources":[{"name":"FIXTURE_ONLY","sha256":"0"*64}]},
        preprocessing={"protocol_version":"FIXTURE","parameters":{},"code_version":"FIXTURE"},
        split={"split_id":"FIXTURE","method":"FIXTURE","seed":42,"ratios":[.7,.15,.15]})
    a = {"private_root":str(tmp_path),"private_processing_approved":True,
         "approved_by":"FIXTURE ONLY","approval_reference":"FIXTURE ONLY",
         "canonical_manifest_sha256":m.content_hash}
    dst = tmp_path/"projection"
    with pytest.raises(ContractError):
        partition_team_manifest(Access(tmp_path,a,RESEARCH_COMMAND),src,dst,m.content_hash)
    a["manifest_steward_partition_authorized"]=True
    with pytest.raises(ContractError):
        partition_team_manifest(Access(tmp_path,a,RESEARCH_COMMAND),src,dst,"0"*64)
    assert not dst.exists()
    fp=partition_team_manifest(Access(tmp_path,a,RESEARCH_COMMAND),src,dst,m.content_hash)
    a["frozen_manifest_sha256"]=fp
    derived=Manifest(dst,Access(tmp_path,a,RESEARCH_COMMAND))
    assert derived.benchmark_hash==m.content_hash
    metadata,texts,y=derived.load("train")
    assert metadata[0]["user_id"]==records[0].user_key
    assert metadata[0]["instrument_family"] == metadata[0]["label_type"] == "unknown"
    assert texts==[list(records[0].segments)]
    assert np.array_equal(y,[[1,2,3,4,5]])
    with pytest.raises(ContractError):
        derived.load("test")

    # Bar's approved source is a sibling of our private A3 workspace; no copy
    # or write to the canonical source is necessary. Verify the explicit path
    # gate and the unchanged original bytes with the fabricated manifest.
    before={name:file_hash(src/name) for name in ("manifest.json","users.jsonl")}
    isolated=tmp_path/"isolated_a3"; isolated.mkdir()
    external={**a,"private_root":str(isolated)}
    target=isolated/"projection"
    with pytest.raises(ContractError,match="External canonical source"):
        partition_team_manifest(Access(isolated,external,RESEARCH_COMMAND),src,target,m.content_hash)
    external["canonical_manifest_source"]=str(tmp_path/"wrong")
    with pytest.raises(ContractError,match="External canonical source"):
        partition_team_manifest(Access(isolated,external,RESEARCH_COMMAND),src,target,m.content_hash)
    external["canonical_manifest_source"]=str(src.resolve())
    with pytest.raises(ContractError,match="Projection path outside"):
        partition_team_manifest(Access(isolated,external,RESEARCH_COMMAND),src,tmp_path/"other",m.content_hash)
    assert not target.exists()
    assert partition_team_manifest(Access(isolated,external,RESEARCH_COMMAND),src,target,m.content_hash)==fp
    assert {name:file_hash(src/name) for name in before}==before
