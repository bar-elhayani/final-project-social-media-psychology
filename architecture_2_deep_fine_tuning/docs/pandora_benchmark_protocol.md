# TraitScope shared PANDORA benchmark, protocol v1

**Status.** Protocol v1 is final and approved by the whole team (confirmed by Bar). The final approved manifest
has SHA-256 `2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962`. It is the approved
version of the manifest built from the proposed one (hash `3d47689569d0190a8f36e5d31e2ecea6d2a4ac82713bc41424e9f83c348d5723`):
loaded independently with their expected hashes, the two manifests have identical records, records SHA-256 and
splits, and differ only in the header `status`; the approval file and the original build report hashes match. Configuration:
`benchmark/configs/pandora_benchmark_v1.json`. Builder: `src/benchmark/pandora.py`. Manifest format:
`docs/benchmark_manifest_contract.md`. Architecture 2 results on this benchmark: `docs/architecture2_results.md`.

## Data access (read first)
The PANDORA page (https://psy.takelab.fer.hr/datasets/all/pandora/) requires a dataset request form and
states terms of use: no transferring or reproducing any part of the dataset; no attempts to identify or
contact users; no public display of usernames or sensitive messages; checking through the Reddit API whether
users removed content or deleted accounts; public reporting in aggregate only.

The manifest contains comment text, so it is part of the dataset even though usernames are replaced.
On 21 December 2026 Bar confirmed authorization to use PANDORA in this project, including use on the BGU
cluster and by the team. Share it only within that scope, and never through git.
**Open data-governance issue:** the Reddit removal check (whether users deleted content or accounts) has not
been done. It must be discussed with the supervisor and, if needed, the dataset authors. Nothing in this
repository or the results reports claims that it was completed.

## Protocol
- Users with all five Big Five scores; `description`-based labels excluded; `scores` and `percentiles` kept.
- Original PANDORA values on 0 to 100. No questionnaire-specific harmonization, no neuroticism inversion.
- No gender or age filtering.
- Comments: `lang == en`, at least 5 words; empty, deleted and removed comments dropped.
- Exact duplicates removed within a user (earliest kept) and between users (all copies).
- The 41 subreddits in `personality_subreddits_41_v1.json` excluded; the original experiment's LEAK regex applied.
- At least 1,000 usable words before sampling. Whole comments in a seeded random order per user (seed 42) up to
  1,000 words, never above 1,100. Users whose selection is outside 900 to 1,100 words are excluded.
- User-level train/validation/test 70/15/15, seed 42, stratified by test name and label type.

Limitations to report: the scores mix questionnaires and two scales (raw and percentile), and the trait
direction of each questionnaire was not independently verified. Neuroticism was not inverted and no
questionnaire-specific harmonization was applied. These limitations remain unresolved.

## Manifest
A directory outside git: `manifest.json` (header: status, source file hashes, parameters, code version,
split plan, record hash) and `users.jsonl`, one user per line:

    {"user_key": "u_<32 hex>", "split": "train|validation|test", "segments": ["comment", ...],
     "targets": {"O": 0-100, "C": ..., "E": ..., "A": ..., "N": ...}}

## Consuming the same inputs and splits
    from src.benchmark.contract import load_manifest
    m = load_manifest(path, expected_hash=HASH, require_approved=True)   # after approval
    for r in m.split_records("train"):
        r.user_key, r.segments, r.targets                                # targets in O, C, E, A, N order

- Use `segments` as given and in order. Do not re-filter, re-sample or re-split.
- If your model cannot read all of a user's text, report how you truncated; do not change the manifest.
- Report coverage over all users of a split. Primary metric: macro Pearson; also Spearman, MAE, RMSE.
- Choose models on validation only. Evaluate test once, after all choices are fixed (Architecture 2 did so with
  one prespecified checkpoint).

## Teammates without a transfer
A teammate with their own authorized copy of the two raw files can build locally with the same code and
configuration (no salt needs to be shared). Text, targets and splits are then identical; user keys, line order
and the manifest hash differ. Compare the content fingerprint:

    import hashlib, json
    rows = sorted(json.dumps([r.split, list(r.segments), list(r.targets)]) for r in m.records)
    print(hashlib.sha256("\n".join(rows).encode()).hexdigest())

## Build results
Aggregate figures from the original build report of the proposed manifest, whose records equal those of the approved manifest (all counts are aggregates; no participant data).

| | train | validation | test | total |
|---|---|---|---|---|
| Users | 800 | 172 | 171 | 1,143 |
| Score labels / percentile labels | 467 / 333 | 98 / 74 | 100 / 71 | |
| Chunks (real tokenizer) | 2,733 | 583 | not opened at design time | |
| Chunks per user: mean | 3.42 | 3.39 | | |
| median / p95 / max | 3 / 4 / 6 | 3 / 4 / 8 | | |

Funnel: 10,295 profile rows, 1,568 with all five Big Five scores, 144 excluded by label type, 1,424 label
eligible. Of 17,640,062 comment rows, 2,563,884 belong to label-eligible users and 2,165,279 were usable before
filters (250,284 too short, 148,291 other language, 30 deleted or empty). For these users the filters removed
3,319 comments by the leakage regex, 165,539 within-user duplicates, 3,551 comments shared between users and
186,187 comments from the 41 excluded subreddits. 279 users had too little text and 2 users fell outside the
900 to 1,100 word range, leaving 1,143.

- Selected words per user: mean 1,027.45 (SD 25.91, median 1,019). Selected comments per user: mean 29.03.
- Duplicate comments across splits: 0 exact, 0 ignoring case and spacing.
- The same manifest, splits, tokenizer identity and pretrained weights were used in all nine Architecture 2
  runs and in the test evaluation.
- Per-split score and questionnaire distributions, and the content fingerprint, are in the private build
  report kept with the manifest outside git.
