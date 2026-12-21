# TraitScope shared PANDORA benchmark, protocol v1

**Status.** Protocol finalized by Bar. Approval by the other team members is **not yet confirmed**, so the
manifest is `proposed`. Configuration: `benchmark/configs/pandora_benchmark_v1.json`.
Builder: `src/benchmark/pandora.py`. Manifest format: `docs/benchmark_manifest_contract.md`.

## Data access (read first)
The PANDORA page (https://psy.takelab.fer.hr/datasets/all/pandora/) requires a dataset request form and
states terms of use: no transferring or reproducing any part of the dataset; no attempts to identify or
contact users; no public display of usernames or sensitive messages; checking through the Reddit API whether
users removed content or deleted accounts; public reporting in aggregate only.

The manifest contains comment text, so it is part of the dataset even though usernames are replaced.
On 21 December 2026 Bar confirmed authorization to use PANDORA in this project, including use on the BGU
cluster and by the team. Share it only within that scope, and never through git.
The Reddit removal check is not implemented; ask the supervisor or the dataset authors how to handle it.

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
direction of each questionnaire was not independently verified.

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
- Choose models on validation only. Evaluate test once, after all choices are fixed.

## Teammates without a transfer
A teammate with their own authorized copy of the two raw files can build locally with the same code and
configuration (no salt needs to be shared). Text, targets and splits are then identical; user keys, line order
and the manifest hash differ. Compare the content fingerprint:

    import hashlib, json
    rows = sorted(json.dumps([r.split, list(r.segments), list(r.targets)]) for r in m.records)
    print(hashlib.sha256("\n".join(rows).encode()).hexdigest())

## Build results (proposed manifest)
| | train | validation | test | total |
|---|---|---|---|---|
| Users | 800 | 172 | 171 | 1,143 |
| Chunks (real tokenizer) | 2,733 | 583 | not opened | |
| Chunks per user: mean | 3.42 | 3.39 | | |
| median / p95 / max | 3 / 4 / 6 | 3 / 4 / 8 | | |

- Selected words per user: mean 1,027.45. Selected comments per user: mean 29.03.
- Duplicate comments across splits: 0 exact, 0 ignoring case and spacing.
- Two users were excluded by the 900 to 1,100 word range.
- Per-split score and questionnaire distributions, the full exclusion funnel, the manifest hash and the content
  fingerprint are in `shared_build_summary.json`, kept with the manifest outside git. Record the hash here when
  the team approves the manifest.
