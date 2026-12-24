"""Data-steward adapter for an approved combined canonical manifest.

This is deliberately not called by model selection. It requires a separate
steward authorization because it reads held-out payloads to partition them.
"""
from pathlib import Path
from .manifest import *
from .gates import Access
import tempfile
import shutil

TEAM_PROTOCOL_COMMIT = "2c53863f0e5861eadbd3080bcc96a17ebebf889f"
TEAM_MANIFEST_V1 = "2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962"

def partition_team_manifest(access: Access, source: Path, destination: Path, expected_hash: str):
    """Project the approved shared benchmark, never re-sample or alter text.

    The original combined users.jsonl contains held-out material; only a
    separately authorized steward may execute this operation.
    """
    from src.benchmark.contract import load_manifest, ManifestError
    require(access.approval.get("manifest_steward_partition_authorized") is True,
            "Separate data-steward partition approval required")
    source, destination = source.resolve(), destination.resolve()
    require(destination.is_relative_to(access.private.resolve()),
            "Projection path outside private root")
    # On Bar's cluster the canonical two-file manifest already exists outside
    # the isolated A3 workspace. A steward can explicitly authorize that one
    # absolute directory; do not grant access to arbitrary neighboring paths.
    if not source.is_relative_to(access.private.resolve()):
        approved = access.approval.get("canonical_manifest_source")
        require(isinstance(approved, str) and Path(approved).is_absolute() and
                source == Path(approved).resolve(), "External canonical source not explicitly approved")
        require(not any((p / ".git").exists() for p in (source, *source.parents)),
                "Canonical source must be outside Git checkout")
        require(all((source / name).is_file() and (source / name).resolve().parent == source
                    for name in ("manifest.json", "users.jsonl")), "Canonical files missing or outside approved source")
    require(not destination.is_relative_to(source) and not source.is_relative_to(destination),
            "Canonical source and projection must be separate")
    require(not destination.exists(), "Destination exists")
    require(access.approval.get("canonical_manifest_sha256") == expected_hash and
            isinstance(expected_hash, str) and re.fullmatch(r"[0-9a-f]{64}", expected_hash),
            "Approved canonical manifest hash required")
    try:
        original = load_manifest(source, expected_hash=expected_hash, require_approved=True)
    except (ManifestError, ValueError) as exc:
        raise ContractError("Shared manifest contract or hash verification failed") from exc
    h = original.header
    require(h["dataset"]["name"] == "PANDORA" and h["targets"]["score_min"] == 0 and
            h["targets"]["score_max"] == 100, "Expected PANDORA OCEAN range 0-100")
    require(h["split"]["seed"] == 42 and h["split"]["ratios"] == [0.7, 0.15, 0.15],
            "Unexpected shared split protocol")
    meta, payload, labels = [], {s: [] for s in SPLITS}, {s: [] for s in SPLITS}
    seen = set()
    for r in original.records:
        comments = list(r.segments)
        words = sum(len(c.split()) for c in comments)
        require(r.targets is not None and comments and 900 <= words <= 1100,
                "Missing labels/text or shared word budget mismatch")
        for c in comments:
            normalized = normalize(c).casefold()
            require(len(c.split()) >= 5 and normalized not in REMOVED and normalized not in seen,
                    "Shared manifest violates comment validity or duplicate audit")
            seen.add(normalized)
        meta.append({"user_id": r.user_key, "split": r.split, "n_words": words,
                     "n_comments": len(comments), "instrument_family": "unknown",
                     "label_type": "unknown", "pilot_seen": "unknown",
                     "text_sha256": text_hash(comments)})
        payload[r.split].append({"user_id": r.user_key, "comments": comments})
        labels[r.split].append({"user_id": r.user_key, **dict(zip(TRAITS, r.targets))})
    # Publish only a complete, validated projection; private root and ACLs
    # remain the steward's responsibility.
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".projection-", dir=destination.parent))
    try:
        write_csv(temp/"manifest.csv", FIELDS, meta)
        for split in SPLITS:
            d = temp/split; d.mkdir(mode=0o700)
            write_csv(d/"labels.csv", ("user_id", *TRAITS), labels[split])
            with (d/"texts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for row in payload[split]:
                    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
        fp = seal(temp, False, {"dataset": "PANDORA", "fixture": False,
                  "source_format": "team-contract-1.0", "canonical_manifest_sha256": expected_hash,
                  "canonical_records_sha256": h["records_sha256"],
                  "canonical_cohort_sha256": original.cohort_hash(),
                  "canonical_split_sha256": original.split_hash(),
                  "protocol_commit": TEAM_PROTOCOL_COMMIT, "preserve_whitespace": True})
        temp.rename(destination)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return fp

def partition_combined(access: Access, source: Path, destination: Path, expected_hashes: dict,*, verified_reference:str):
    require(access.approval.get("manifest_steward_partition_authorized") is True,"Separate data-steward partition approval required")
    require(source.resolve().is_relative_to(access.private.resolve()) and destination.resolve().is_relative_to(access.private.resolve()),"Manifest path outside private root")
    require(bool(verified_reference) and not destination.exists(),"Missing provenance or destination exists")
    names=("manifest.csv","texts.jsonl","labels.csv")
    require(all(expected_hashes.get(n)==file_hash(source/n) for n in names),"Combined source fingerprint mismatch")
    meta=list(rows(source/"manifest.csv"))
    ids=[r["user_id"] for r in meta]
    require(len(set(ids))==len(ids) and all(ID_PATTERN.fullmatch(x) for x in ids),"Invalid canonical IDs")
    require(all(set(r)==set(FIELDS) and r["split"] in SPLITS for r in meta),"Canonical schema mismatch")
    # Only the small canonical user-level corpus is loaded; raw comment corpus uses SQLite builder.
    with (source/"texts.jsonl").open(encoding="utf-8") as f:
        texts=[json.loads(line) for line in f]
    labels=list(rows(source/"labels.csv"))
    require(len(texts)==len(labels)==len(ids) and len({r["user_id"] for r in texts})==len(ids) and len({r["user_id"] for r in labels})==len(ids),"Combined payload duplicates/missing")
    ti={r["user_id"]:r for r in texts}; li={r["user_id"]:r for r in labels}
    require(set(ti)==set(li)==set(ids),"Combined cohort mismatch")
    seen={}
    for r in meta:
        uid=r["user_id"]; t=ti[uid]; l=li[uid]
        require(set(t)=={"user_id","comments"} and set(l)=={"user_id",*TRAITS},"Canonical payload schema mismatch")
        cs=t["comments"]; y=np.array([float(l[k]) for k in TRAITS])
        require(np.isfinite(y).all() and ((y>=0)&(y<=100)).all(),"Invalid canonical labels")
        require(isinstance(cs,list) and len(cs)==int(r["n_comments"]) and len(set(cs))==len(cs) and 900<=sum(len(x.split()) for x in cs)==int(r["n_words"])<=1100 and text_hash(cs)==r["text_sha256"],"Canonical comment hash/count mismatch")
        for c in cs:
            require(c==normalize(c) and c.lower() not in REMOVED and len(c.split())>=5,"Invalid canonical comment")
            require(c not in seen or seen[c]==uid,"Cross-author exact text duplicate")
            seen[c]=uid
    destination.mkdir(parents=True)
    write_csv(destination/"manifest.csv",FIELDS,meta)
    for s in SPLITS:
        d=destination/s; d.mkdir()
        subset=[r["user_id"] for r in meta if r["split"]==s]
        write_csv(d/"labels.csv",("user_id",*TRAITS),[li[u] for u in subset])
        with (d/"texts.jsonl").open("w",encoding="utf-8",newline="\n") as f:
            for u in subset:f.write(json.dumps(ti[u],ensure_ascii=False,separators=(",",":"))+"\n")
    # Derived seal must be independently approved by team; original source hash retained.
    return seal(destination,False,{"dataset":"PANDORA","fixture":False,"source_files":expected_hashes,"canonical_reference":verified_reference})
