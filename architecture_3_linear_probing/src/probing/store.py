"""Hash-keyed atomic per-author NPZ store; immutable identities, corruption detection."""
from pathlib import Path
import json
import os
import tempfile
import numpy as np
from .util import *

class Store:
    def __init__(self, root: Path, manifest_hash: str, config: dict, shape: tuple[int,int], *, code_identity: str | None = None):
        # Only an explicitly verified prior lock may supply a legacy code identity.
        self.identity={"manifest":manifest_hash,"config":config,"code":code_identity if code_identity is not None else code_hash(),"shape":list(shape)}
        self.root=root/digest(self.identity)[:32]; self.root.mkdir(parents=True,exist_ok=True)
        self.shape=shape
    def record(self, row):
        return {"identity":self.identity,"user_id":row["user_id"],"split":row["split"],"text_sha256":row["text_sha256"]}
    def path(self,row):
        return self.root/(digest(self.record(row))[:32]+".npz")
    def get(self,row):
        path=self.path(row)
        if not path.is_file(): return None
        try:
            with np.load(path,allow_pickle=False) as z:
                a=z["features"]; meta=json.loads(str(z["metadata"])); telemetry=json.loads(str(z["telemetry"]))
            if meta!=self.record(row) or a.shape!=self.shape or a.dtype!=np.float32 or not np.isfinite(a).all() or telemetry.get("token_coverage")!=1.0:
                return None
            return a,telemetry
        except (OSError,ValueError,KeyError,EOFError):
            return None
    def put(self,row,a,telemetry):
        a=np.asarray(a)
        require(a.shape==self.shape and a.dtype==np.float32 and np.isfinite(a).all() and telemetry.get("token_coverage")==1.0,"Invalid feature")
        fd,tmp=tempfile.mkstemp(dir=self.root,suffix=".tmp")
        try:
            with os.fdopen(fd,"wb") as f:
                np.savez(f,features=a,metadata=json.dumps(self.record(row),sort_keys=True),telemetry=json.dumps(telemetry,allow_nan=False))
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp,self.path(row))
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    def assemble(self,rows,allow_missing=False):
        ids=[r["user_id"] for r in rows]
        require(len(set(ids))==len(ids),"Duplicate feature request")
        matrix=np.full((len(rows),*self.shape),np.nan,dtype=np.float32)
        missing=[]; telemetry=[]
        for i,r in enumerate(rows):
            item=self.get(r)
            if item is None: missing.append(i)
            else: matrix[i]=item[0]; telemetry.append(item[1])
        require(not missing or allow_missing,"Incomplete feature store")
        return matrix,missing,telemetry
