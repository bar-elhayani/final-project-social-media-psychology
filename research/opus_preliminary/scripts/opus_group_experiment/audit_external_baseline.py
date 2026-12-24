#!/usr/bin/env python3
"""Independent audit of the external-global-mean baseline (reads profiles + participant list; no model calls, no text).
Recomputes the baseline from author_profiles.csv with the documented rule, checks user-level separation from the 400 participants,
describes the composition of the external pool and the sensitivity of the baseline MAE to alternative definitions.
Prints/writes AGGREGATES only (no usernames). Output: <run>/external_baseline_audit.json (refuses to overwrite)."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json
cfg = load_config(); work = abspath(cfg['paths']['work_dir']); run = os.path.join(work, 'runs', 'main_v1'); outp = os.path.join(run, 'external_baseline_audit.json')
if os.path.exists(outp): sys.exit('exists: refusing to overwrite')
A = pd.read_csv(abspath(cfg['paths']['profiles'])); A['full_b5'] = A[TRAITS].notna().all(axis=1)
P = load_json(os.path.join(work, 'participants', 'participants_48a1d12bb5.json')); part = {u['username'] for u in P['users']}
members = {m['username'] for l in open(os.path.join(run, 'groups_private.jsonl'), encoding='utf-8') for m in json.loads(l)['members']}
base = load_json(os.path.join(run, 'baseline_constants.json')); refs = load_json(os.path.join(run, 'group_reference_scores.json'))
excl = cfg['eligibility']['exclude_label_types']
ext = A[A.full_b5 & ~A['type'].isin(excl) & ~A.author.isin(part)]
R = {'participants_in_list': len(part), 'participants_in_groups': len(members), 'participant_list_equals_group_members': part == members,
     'participants_found_in_profiles': int(A.author.isin(part).sum()), 'profiles_rows': int(len(A)), 'profiles_unique_authors': int(A.author.nunique()),
     'overlap_external_and_participants': int(len(set(ext.author) & part)), 'external_n': int(len(ext)), 'external_n_unique_authors': int(ext.author.nunique()),
     'rule': 'full Big Five present AND label type not in %s AND author not among the 400 participants' % excl,
     'recomputed_equals_stored_all': {t: bool(abs(ext[t].mean() - base['external_mean_all'][t]) < 1e-9) for t in TRAITS}, 'stored_n_external': base['n_external_users'],
     'recomputed_n_by_gender': {g: int((ext.gender == g).sum()) for g in ('m', 'f')}, 'gender_missing_or_other_in_external': int((~ext.gender.isin(['m', 'f'])).sum()),
     'gender_value_counts_external': {str(k): int(v) for k, v in ext.gender.fillna('missing').value_counts().items()},
     'type_counts_external': {str(k): int(v) for k, v in ext['type'].value_counts().items()}, 'type_counts_participants': {str(k): int(v) for k, v in A[A.author.isin(part)]['type'].value_counts().items()},
     'test_name_counts_external': {str(k): int(v) for k, v in ext.test_name.fillna('missing').value_counts().items()}, 'test_name_counts_participants': {str(k): int(v) for k, v in A[A.author.isin(part)].test_name.fillna('missing').value_counts().items()},
     'participants_with_description_labels': int(A[A.author.isin(part)]['type'].isin(excl).sum()),
     'external_has_english_comment_count_stats': {'median_en_comments': float(ext.en_comments.median()), 'share_with_zero_en_comments': float((ext.en_comments.fillna(0) == 0).mean())},
     'participants_mean': {t: float(A[A.author.isin(part)][t].mean()) for t in TRAITS}, 'external_mean_all': {t: float(ext[t].mean()) for t in TRAITS}, 'external_sd_all': {t: float(ext[t].std()) for t in TRAITS}}
Y = np.array([[r[t] for t in TRAITS] for r in refs]); gen = np.array([r['gender'] for r in refs]); macro = lambda c: float(np.abs(Y - c).mean())
alts = {'stored_external_all': np.array([base['external_mean_all'][t] for t in TRAITS])}
known = ext[ext.gender.isin(['m', 'f'])]
alts['external_known_gender_mf_only'] = known[TRAITS].mean().values
alts['external_mf_equal_weight'] = (known[known.gender == 'm'][TRAITS].mean().values + known[known.gender == 'f'][TRAITS].mean().values) / 2
alts['external_same_test_names_as_participants'] = ext[ext.test_name.isin(set(A[A.author.isin(part)].test_name.dropna()))][TRAITS].mean().values
alts['external_scores_type_only'] = ext[ext['type'] == 'scores'][TRAITS].mean().values
alts['external_with_description_labels'] = A[A.full_b5 & ~A.author.isin(part)][TRAITS].mean().values
alts['participants_overall_mean_(oracle, uses evaluation targets; NOT a valid baseline)'] = A[A.author.isin(part)][TRAITS].mean().values
R['alternatives_macro_mae_on_40_groups'] = {k: {'mean': dict(zip(TRAITS, map(float, v))), 'macro_mae': macro(v)} for k, v in alts.items()}
R['alternative_n'] = {'known_gender_mf': int(len(known)), 'same_test_names': int(ext.test_name.isin(set(A[A.author.isin(part)].test_name.dropna())).sum()), 'scores_type_only': int((ext['type'] == 'scores').sum())}
R['group_reference_mean_over_40_groups'] = {t: float(Y[:, j].mean()) for j, t in enumerate(TRAITS)}
json.dump(R, open(outp, 'w'), indent=1)
print({k: R[k] for k in ('overlap_external_and_participants', 'external_n', 'recomputed_equals_stored_all', 'participant_list_equals_group_members', 'recomputed_n_by_gender', 'gender_missing_or_other_in_external', 'participants_with_description_labels')})
print({k: round(v['macro_mae'], 2) for k, v in R['alternatives_macro_mae_on_40_groups'].items()}); print(R['alternative_n']); print(R['type_counts_external'], R['type_counts_participants']); print(R['test_name_counts_external']); print(R['test_name_counts_participants']); print(R['gender_value_counts_external']); print(R['external_has_english_comment_count_stats'])
