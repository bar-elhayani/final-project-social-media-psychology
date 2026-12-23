import json
from pathlib import Path
import numpy as np
import pytest
from src.probing.manifest import FIELDS,write_csv,seal
from src.probing.util import text_hash,TRAITS

@pytest.fixture
def manifest_fixture(tmp_path):
    root=tmp_path/"synthetic_fixture"; root.mkdir()
    metadata=[]
    for si,split in enumerate(("train","validation","test")):
        folder=root/split; folder.mkdir()
        text_rows=[]; label_rows=[]
        for i in range(8):
            uid=f"{si*100+i+1:016x}"
            comments=[" ".join([f"fixture{si}-{i}-{k}"]+["dummy"]*99) for k in range(10)]
            metadata.append({"user_id":uid,"split":split,"n_words":1000,"n_comments":10,"instrument_family":"fixture","label_type":"score","pilot_seen":"unknown","text_sha256":text_hash(comments)})
            text_rows.append({"user_id":uid,"comments":comments}); label_rows.append({"user_id":uid,**{t:i*10+j for j,t in enumerate(TRAITS)}})
        (folder/"texts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in text_rows),encoding="utf-8")
        write_csv(folder/"labels.csv",("user_id",*TRAITS),label_rows)
    write_csv(root/"manifest.csv",FIELDS,metadata)
    seal(root,True,{"dataset":"TEST ONLY","fixture":True})
    return root
