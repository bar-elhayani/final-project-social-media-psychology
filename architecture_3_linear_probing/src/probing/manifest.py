"""Split-sharded manifest reader. Test text and labels are never opened by train/validation."""
from __future__ import annotations
import csv
import json
import re
from pathlib import Path
import numpy as np
from .util import *
from .gates import Access

FIELDS = ("user_id","split","n_words","n_comments","instrument_family","label_type","pilot_seen","text_sha256")
ID_PATTERN = re.compile(r"^(?:[0-9a-f]{16,64}|u_[0-9a-f]{32})$")
REMOVED = {"[deleted]", "[removed]"}

def normalize(text: str) -> str:
    return " ".join(text.split())

def rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def write_csv(path: Path, fields, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(records)

def seal(root: Path, candidate: bool, provenance: dict) -> str:
    paths = ["manifest.csv"] + [f"{s}/{f}" for s in SPLITS for f in ("texts.jsonl","labels.csv")]
    files = {name:file_hash(root/name) for name in paths}
    info = {"files":files,"candidate":candidate,"provenance":provenance}
    fingerprint = digest(info)
    atomic_json(root/"manifest.sha256.json", {**info,"fingerprint":fingerprint})
    return fingerprint

class Manifest:
    def __init__(self, root: Path, access: Access | None = None, *, fixture=False):
        self.root = root
        self.info = read_json(root/"manifest.sha256.json")
        base = {k:v for k,v in self.info.items() if k != "fingerprint"}
        self.fingerprint = self.info["fingerprint"]
        require(self.fingerprint == digest(base), "Manifest seal mismatch")
        self.fixture = fixture
        provenance = self.info.get("provenance", {})
        self.team_projection = provenance.get("source_format") == "team-contract-1.0"
        self.benchmark_hash = provenance.get("canonical_manifest_sha256", self.fingerprint)
        if not fixture:
            require(access is not None, "Real manifest requires access gate")
            require(self.info.get("provenance",{}).get("dataset") == "PANDORA" and self.info.get("provenance",{}).get("fixture") is not True, "Real dataset provenance missing")
            require(self.root.resolve().is_relative_to(access.private.resolve()), "Manifest outside approved private root")
            access.approve_manifest(self.fingerprint, self.info["candidate"])
            if self.team_projection:
                require(access.approval.get("canonical_manifest_sha256") == self.benchmark_hash
                        and re.fullmatch(r"[0-9a-f]{64}", self.benchmark_hash),
                        "Canonical benchmark hash approval missing")
        else:
            require(self.info.get("provenance",{}).get("fixture") is True, "Fixture mode cannot open real manifest")
        self.access = access
        self._verify("manifest.csv")
        self.meta = list(rows(root/"manifest.csv"))
        ids = [r.get("user_id","") for r in self.meta]
        require(all(ID_PATTERN.fullmatch(i) for i in ids) and len(ids)==len(set(ids)), "Invalid/duplicate pseudonyms")
        require(all(set(r)==set(FIELDS) and r["split"] in SPLITS and r["instrument_family"] and r["label_type"] and r["label_type"].lower()!="description" for r in self.meta), "Manifest metadata schema invalid")
        require(all(900<=int(r["n_words"])<=1100 and int(r["n_comments"])>0 and r["pilot_seen"] in ("true","false","unknown") and re.fullmatch(r"[0-9a-f]{64}",r["text_sha256"]) for r in self.meta), "Manifest metadata invalid")
        self._seen_texts: dict[str,str] = {}
        require(len({r["split"] for r in self.meta})==3, "Missing split")
    def _verify(self, name: str):
        require(self.info["files"].get(name)==file_hash(self.root/name), "Manifest file integrity failure")
    def metadata(self, split: str):
        require(split in SPLITS, "Unknown split")
        return [r for r in self.meta if r["split"]==split]
    def load(self, split: str, *, lock: Path | None=None, team: Path | None=None):
        if split=="test":
            require(self.access is not None and lock is not None and team is not None, "Held-out test denied")
            self.access.test(self.fingerprint,lock,team)
        m = self.metadata(split)
        for filename in ("texts.jsonl","labels.csv"):
            self._verify(f"{split}/{filename}")
        with (self.root/split/"texts.jsonl").open(encoding="utf-8") as f:
            texts = [json.loads(line) for line in f]
        labs = list(rows(self.root/split/"labels.csv"))
        ids = [r["user_id"] for r in m]
        require(ids==[r["user_id"] for r in texts]==[r["user_id"] for r in labs], "Author/order mismatch")
        require(all(set(l)=={"user_id",*TRAITS} for l in labs), "Label schema not strict OCEAN")
        y = np.array([[float(l[t]) for t in TRAITS] for l in labs], dtype=np.float64)
        require(y.shape==(len(ids),5) and np.isfinite(y).all() and ((y>=0)&(y<=100)).all(), "Invalid OCEAN labels")
        for r,t in zip(m,texts):
            require(set(t)=={"user_id","comments"} and isinstance(t["comments"],list), "Text payload contains metadata or invalid comment list")
            c = t["comments"]
            require(all(isinstance(x,str) and (self.team_projection or x==normalize(x)) and normalize(x).casefold() not in REMOVED and len(x.split())>=5 for x in c), "Invalid comment")
            require(len(c)==len(set(c))==int(r["n_comments"]) and sum(len(x.split()) for x in c)==int(r["n_words"]) and text_hash(c)==r["text_sha256"], "Comment count/order/hash mismatch")
            for x in c:
                h=digest(normalize(x).casefold() if self.team_projection else x)
                require(self._seen_texts.get(h,r["user_id"])==r["user_id"], "Cross-author duplicate")
                self._seen_texts[h]=r["user_id"]
        return m,[t["comments"] for t in texts],y
