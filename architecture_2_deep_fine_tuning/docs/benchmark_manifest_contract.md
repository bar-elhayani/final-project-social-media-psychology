# Shared benchmark manifest contract, version 1.0

**Status: proposal. Needs approval by all three team members.** It builds on
`week1_benchmark_definition.md` and decides nothing that document leaves open.
Code: `src/benchmark/` (standard library only, usable by every architecture).

## Files

A manifest is a directory outside version control:

| File | Content |
|---|---|
| `manifest.json` | header |
| `users.jsonl` | one user per line, UTF-8, `\n` separated; line order is the official order |

## Header

All fields are required; no others are allowed. "Text" means a non-empty UTF-8 string;
"integer" excludes booleans and floats; SHA-256 means 64 lowercase hex characters.

| Field | Rule |
|---|---|
| `contract_version` | `"1.0"` |
| `manifest_id`, `manifest_version` | text |
| `status` | `"synthetic"`, `"proposed"` or `"approved"`; only `approved` can start a production run |
| `dataset.name`, `dataset.version` | text |
| `dataset.sources` | list of objects with exactly `name` (file name without a path) and `sha256`; names unique; empty only for `synthetic` |
| `preprocessing.protocol_version` | text: version of the cleaning and selection rules |
| `preprocessing.parameters` | object of JSON values with finite numbers, no personal data; if present, `words_per_user` is a positive integer and `seed` a non-negative integer |
| `preprocessing.code_version` | text: commit or version of the preprocessing code |
| `targets.order` | `["O","C","E","A","N"]` |
| `targets.score_min`, `score_max` | finite numbers, min below max (proposed 0 and 100) |
| `split.split_id`, `split.method` | text |
| `split.seed` | non-negative integer |
| `split.ratios` | `[train, validation, test]`: three finite positive numbers summing to 1 within 1e-6 |
| `num_users` | non-negative integer equal to the lines in `users.jsonl` |
| `records_sha256` | SHA-256 of `users.jsonl` |

The ratios are the declared plan; they are not compared with the actual split sizes.

The **manifest hash** is SHA-256 of the header as canonical JSON. The team records it
when approving. The `status` field alone proves nothing, so `require_approved=True`
requires that hash as `expected_hash` and fails without it.

## Record

| Field | Type | Rule |
|---|---|---|
| `user_key` | string | `u_` + 32 hex, from HMAC-SHA256 of the username with a secret salt |
| `split` | `"train"`, `"validation"`, `"test"` | exactly one per user |
| `segments` | list of strings | final selected comments, in the order to be used |
| `targets` | object or `null` | all of O, C, E, A, N inside the range, or `null` |

## Missing labels

Targets are complete or `null`; partial vectors are not representable. An unlabeled or
textless user stays in the manifest and is counted in coverage. Supervised production
runs reject such users unless each one is listed as an approved exclusion.

## Validation on load

Exact field sets; every header rule above; record types; score range; record hash and count; pseudonymous keys; no
duplicate key; no key in two splits; no empty required split; no identical full text under
two keys in different splits. Nothing is skipped or repaired. Errors give line numbers and
counts, never keys, text or scores.

Not checked: near-duplicate text, single shared comments, personality leakage inside the
text, word budget, and whether the salt was used correctly.

## Privacy

- Pseudonymization is not anonymization. The text can identify its author.
- Keep the salt and the manifest outside the repository and restrict access to both.
- Usernames, gender, age, subreddit and flair have no field. They can still occur inside text.
- `write_manifest` refuses to write a non-synthetic manifest inside a git working tree.

## Use

```python
from src.benchmark.contract import load_manifest
manifest = load_manifest(path, expected_hash=APPROVED_HASH, require_approved=True)
for record in manifest.split_records("train"):
    record.user_key, record.segments, record.targets   # targets in O, C, E, A, N order
```

Architecture 2 maps each record to `UserRecord(user_key, segments, targets)` and then to
`UserChunkDataset` (`src/finetune/benchmark_adapter.py`). The `test` split is returned only
with `final_evaluation=True`. That flag states intent; it is not access control.

## Questions for the team

1. Score range and trait direction, including emotional stability versus neuroticism.
2. Is the 1,000-word budget measured before or after the personality-leakage filters?
3. Are the excluded subreddits the list in `benchmark/configs/personality_subreddits_41_v1.json`?
   The week 1 document names a shorter list.
4. Who holds the salt, and where does the approved manifest live?
5. Which users may be approved exclusions?
6. How is label and questionnaire-source balance across splits checked?
