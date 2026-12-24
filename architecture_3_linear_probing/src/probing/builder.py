"""Provisional disk-backed candidate builder. Runs only on private approved infrastructure."""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
import hashlib
import hmac
import json
import random
import re
import shutil
import sqlite3
import stat
import zipfile
from pathlib import Path
import numpy as np
from .manifest import *
from .gates import Access

ADDITIONAL_DISCLOSURE = re.compile(r"(?i)\b(?:my\s+)?(?:openness|conscientiousness|extraversion|agreeableness|neuroticism|emotional stability)\s*(?:score\s*)?(?:is|:|=)\s*\d+(?:\.\d+)?\s*(?:%|/\s*100|percentile)(?!\w)|(?:https?://)?(?:www\.)?(?:openpsychometrics\.org|bigfive-test\.com|personalityassessor\.com)\b")

def source_csv(root: Path, archive: str, expected: str, extraction: Path) -> Path:
    direct=root/expected
    if direct.is_file():
        return direct
    with zipfile.ZipFile(root/archive) as z:
        matches=[i for i in z.infolist() if Path(i.filename.replace("\\","/")).name==expected]
        require(len(matches)==1,"Expected archive member missing/ambiguous")
        for i in z.infolist():
            name=i.filename.replace("\\","/")
            require(not name.startswith("/") and ".." not in name.split("/") and ":" not in name and not stat.S_ISLNK(i.external_attr>>16),"Unsafe archive member")
        extraction.mkdir(parents=True,exist_ok=True)
        dest=extraction/expected
        require(shutil.disk_usage(extraction).free>matches[0].file_size*1.1,"Insufficient extraction disk")
        tmp=dest.with_suffix(".partial")
        with z.open(matches[0]) as src,tmp.open("wb") as dst:
            shutil.copyfileobj(src,dst,1024*1024)
        require(tmp.stat().st_size==matches[0].file_size,"Archive size mismatch")
        tmp.replace(dest)
        return dest

def choose_comments(comments: list[str], uid: str, seed=42):
    if sum(len(c.split()) for c in comments)<1000:
        return []
    shuffled=list(comments)
    random.Random(f"{seed}:{uid}").shuffle(shuffled)
    selected=[]; n=0
    for c in shuffled:
        w=len(c.split())
        if n+w<=1100:
            selected.append(c); n+=w
        if n>=1000: break
    return selected if n>=900 else []

def split_users(items: list[dict], seed=42, candidates=1000):
    """Exact global counts, stratified interleaving with deterministic rare grouping."""
    n=len(items)
    require(n>=7,"Insufficient authors for three splits")
    targets=[int(n*.7),int(n*.15)]
    targets.append(n-sum(targets))
    require(min(targets)>0,"Empty split")
    groups=defaultdict(list)
    for i,row in enumerate(items):
        groups[(row["instrument_family"],row["label_type"])].append(i)
    strata=defaultdict(list)
    for k, idx in groups.items():
        strata[k if len(idx)>=7 else ("RARE","RARE")].extend(idx)
    y=np.array([r["scores"] for r in items]); sd=np.maximum(y.std(axis=0),1e-9)
    rng=np.random.default_rng(seed); best=None
    for _ in range(candidates):
        remaining=targets.copy(); assignments=[None]*n
        for key,grp in sorted(strata.items()):
            used=[0,0,0]
            for i in rng.permutation(grp):
                # Greatest local proportional deficit, constrained by remaining global capacity.
                k=max((k for k in range(3) if remaining[k]),key=lambda k:((sum(used)+1)*targets[k]/n-used[k],rng.random()))
                assignments[i]=k; used[k]+=1; remaining[k]-=1
        score=max(float(np.max(np.abs((y[np.array(assignments)==k].mean(axis=0)-y.mean(axis=0))/sd))) for k in range(3))
        if best is None or score<best[0]:
            best=(score,assignments)
    return [SPLITS[k] for k in best[1]]

def filter_reason(text, row, username, schema, subreddits, disclosure):
    c=schema["comments"]
    if c.get("lang") and row[c["lang"]].strip().lower()!="en": return "non_english"
    if text.lower() in REMOVED or len(text.split())<5: return "removed_or_short"
    if row[c["subreddit"]].lower().removeprefix("r/") in subreddits: return "personality_subreddit"
    if disclosure.search(text) or ADDITIONAL_DISCLOSURE.search(text): return "disclosure"
    if username and re.search(r"(?i)(?<![\w-])(?:u/)?"+re.escape(username)+r"(?![\w-])",text): return "self_username"
    return None

def build(access: Access, source: Path, dest: Path, schema_path: Path, subreddit_path: Path, regex_path: Path, key_path: Path, *, candidate_count=1000, fixture=False):
    require(fixture or access.approval.get("candidate_build_authorized") is True,"Candidate construction approval required")
    require(fixture or dest.resolve().is_relative_to(access.private.resolve()),"Candidate outside private root")
    require(not dest.exists(),"Candidate destination already exists")
    schema=read_json(schema_path); p=schema["profiles"]; c=schema["comments"]
    require(schema.get("label_scale")=="0-100" and schema.get("neuroticism_direction")=="higher_is_neuroticism" and schema.get("schema_verified") is True and bool(schema.get("verification_reference")),"Explicit verified label schema required")
    sub=read_json(subreddit_path)
    require(isinstance(sub,list) and (fixture or len(set(x.lower() for x in sub))==41),"Canonical 41 subreddit list unavailable")
    sub={x.lower().removeprefix("r/") for x in sub}
    pattern=regex_path.read_text(encoding="utf-8-sig").strip(); require(bool(pattern),"Canonical disclosure regex missing")
    disclosure=re.compile(pattern,re.I)
    key=key_path.read_bytes(); require(len(key)>=32,"HMAC secret must contain at least 32 bytes")
    work=dest.parent/(dest.name+".work"); work.mkdir(parents=True,exist_ok=False)
    profiles=source_csv(source,"pandora_profiles.zip","author_profiles.csv",work)
    comments=source_csv(source,"pandora_comments.zip","all_comments_since_2015.csv",work)
    counts=Counter(); users={}; pseudonyms=set()
    pilot_path=schema.get("pilot_users_file"); pilots=None
    if pilot_path:
        pilots=set(Path(pilot_path).read_text(encoding="utf-8").splitlines())
    for row in rows(profiles):
        counts["profiles"]+=1
        try:
            scores=[float(row[p[t]]) for t in TRAITS]
        except (ValueError,TypeError):
            counts["invalid_scores"]+=1; continue
        if not all(np.isfinite(scores)) or not all(0<=v<=100 for v in scores) or row[p["label_type"]].strip().lower() in ("","description") or not row[p["instrument_family"]].strip():
            counts["invalid_profiles"]+=1; continue
        u=row[p["author"]].strip()
        require(bool(u) and u not in users,"Duplicate or blank raw author")
        uid=hmac.new(key,u.encode(),hashlib.sha256).hexdigest()[:16]
        require(uid not in pseudonyms,"Pseudonym collision"); pseudonyms.add(uid)
        users[u]={"user_id":uid,"scores":scores,"instrument_family":row[p["instrument_family"]],"label_type":row[p["label_type"]],"pilot_seen":"unknown" if pilots is None else str(u in pilots).lower()}
    counts["eligible_profiles"]=len(users)
    db=sqlite3.connect(work/"comments.sqlite")
    db.execute("CREATE TABLE comments (uid TEXT, h TEXT, body TEXT, chronology TEXT, ident TEXT, PRIMARY KEY(uid,h))")
    db.execute("CREATE INDEX text_hash ON comments(h)")
    db.execute("CREATE TABLE removed (uid TEXT, body TEXT, reason TEXT, h TEXT UNIQUE)")
    for k,row in enumerate(rows(comments)):
        counts["comment_rows"]+=1
        u=row[c["author"]].strip()
        if u not in users: continue
        counts["eligible_author_comments"]+=1
        uid=users[u]["user_id"]; text=normalize(row[c["text"]])
        reason=filter_reason(text,row,u,schema,sub,disclosure)
        h=digest(text)
        if reason:
            counts[reason]+=1
            if text: db.execute("INSERT OR IGNORE INTO removed VALUES(?,?,?,?)",(uid,text,reason,digest([uid,h])))
            continue
        chronology=row[c["chronology"]] if c.get("chronology") else ""
        ident=digest([row.get(c.get("comment_id",""),""),text])
        before=db.total_changes
        db.execute("""INSERT OR IGNORE INTO comments VALUES(?,?,?,?,?)""",(uid,h,text,chronology,ident))
        if db.total_changes==before:
            counts["within_author_duplicates"]+=1
            db.execute("UPDATE comments SET chronology=?,ident=? WHERE uid=? AND h=? AND (chronology>? OR (chronology=? AND ident>?))",(chronology,ident,uid,h,chronology,chronology,ident))
        if k%10000==0: db.commit()
    db.commit()
    db.execute("CREATE TEMP TABLE shared AS SELECT h FROM comments GROUP BY h HAVING COUNT(*)>1")
    counts["cross_author_duplicate_rows"]=db.execute("SELECT COUNT(*) FROM comments WHERE h IN (SELECT h FROM shared)").fetchone()[0]
    db.execute("DELETE FROM comments WHERE h IN (SELECT h FROM shared)")
    eligible=[]
    for user in sorted(users.values(),key=lambda x:x["user_id"]):
        bodies=[r[0] for r in db.execute("SELECT body FROM comments WHERE uid=? ORDER BY chronology,ident,h",(user["user_id"],))]
        chosen=choose_comments(bodies,user["user_id"])
        if not chosen: counts["insufficient_word_budget"]+=1; continue
        eligible.append({**user,"comments":chosen})
    splits=split_users(eligible,candidates=candidate_count)
    dest.mkdir(); metadata=[]; balance={}
    train_ids=set()
    for split in SPLITS:
        folder=dest/split; folder.mkdir()
        subset=[r for r,s in zip(eligible,splits) if s==split]
        if split=="train": train_ids={r["user_id"] for r in subset}
        with (folder/"texts.jsonl").open("w",encoding="utf-8",newline="\n") as f:
            for r in subset:
                f.write(json.dumps({"user_id":r["user_id"],"comments":r["comments"]},ensure_ascii=False,separators=(",",":"))+"\n")
                metadata.append({k:r[k] for k in ("user_id","instrument_family","label_type","pilot_seen")} | {"split":split,"n_words":sum(len(x.split()) for x in r["comments"]),"n_comments":len(r["comments"]),"text_sha256":text_hash(r["comments"])})
        write_csv(folder/"labels.csv",("user_id",*TRAITS),[{"user_id":r["user_id"],**dict(zip(TRAITS,r["scores"]))} for r in subset])
        scores=np.array([r["scores"] for r in subset])
        balance[split]={"n":len(subset),"mean":scores.mean(axis=0).tolist(),"sd":scores.std(axis=0).tolist(),"instruments":dict(Counter(r["instrument_family"] for r in subset)),"label_types":dict(Counter(r["label_type"] for r in subset)),"pilot":dict(Counter(r["pilot_seen"] for r in subset))}
    write_csv(dest/"manifest.csv",FIELDS,metadata)
    # Private reviewer samples, only train-author records; stable reservoir via hashed ordering.
    audit=[]
    for table,reason in (("removed","reason"),("comments","'retained'")):
        sample=[]
        for uid,body,r,h in db.execute(f"SELECT uid,body,{reason},h FROM {table} ORDER BY h"):
            if uid in train_ids:
                sample.append({"user_id":uid,"text":body,"reason":r})
                if len(sample)==200: break
        audit.extend(sample)
    atomic_json(work/"private_audit.json",audit)
    db.close(); counts["users_final"]=len(eligible)
    atomic_json(dest/"aggregate_build_report.json",{"counts":dict(counts),"balance":balance,"manual_audit":"NOT PERFORMED","pilot_metadata_available":pilots is not None})
    prov={"dataset":"PANDORA","fixture":fixture,"schema_sha256":file_hash(schema_path),"subreddits_sha256":file_hash(subreddit_path),"regex_sha256":file_hash(regex_path),"profiles_sha256":file_hash(profiles),"comments_sha256":file_hash(comments),"seed":42,"split_candidates":candidate_count}
    return seal(dest,True,prov)
