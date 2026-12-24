# Source provenance

The candidate starts from the existing `main` commit `e2a5868` and places each architecture in an isolated working directory. The original branches are not modified, merged into main's history, or force-pushed. A snapshot integration avoids path collisions and avoids bringing old user-level prediction files into main history.

| Component | Source | Integration treatment |
| --- | --- | --- |
| A1 | `origin/yahli`, `6082e68211fd9c2264be98dcc8fca72a21b5c827` + local BGU deployment | Current local source files, tests and cluster scripts; original relative layout preserved; see `architecture_1_prompt_engineering/INTEGRATION_SOURCE.txt` |
| A2 / canonical benchmark | `origin/bar`, `2c53863f0e5861eadbd3080bcc96a17ebebf889f` | Original tracked A2 code, tests, benchmark builder, protocol and aggregate results, unchanged under their architecture directory |
| A3 | `origin/menashko`, `6ff22f7cb506b260c2936bedf7eb8193dc897c79` + local BGU deployment | Current local source files, tests and cluster scripts; original relative layout preserved; see `architecture_3_linear_probing/BGU_PATCH_NOTES.md` |
| Preliminary Opus | `origin/bar`, `2c53863f0e5861eadbd3080bcc96a17ebebf889f` | Scripts, configurations, aggregate figures, reports and metrics; excludes participant-level prediction files |

This is a local candidate based on cached Git references. The remote heads must be rechecked before publishing any integration branch. A1 and A3 local patches should be refreshed against the actual final executed versions before release. No model weights, participant manifest, raw posts, private approvals, real predictions or credentials are intentionally carried into this snapshot.

The original generic directory scaffold and BGU example scripts remain in the history of `main` at `e2a5868`; architecture-specific cluster scripts supersede those generic templates. The separately untracked literature-review spreadsheet in the source checkout is not included without explicit review.
