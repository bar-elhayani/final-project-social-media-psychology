#!/usr/bin/env python3
"""Feasibility ONLY (nothing is built or selected for an experiment):
  (a) label-source restriction (e.g. Truity only); (b) extreme-score groups (high/low per trait).
  python3 feasibility_reports.py -> <work_dir>/runs/feasibility_reports.json
(b) necessarily looks at Big Five scores of eligible users, because the question is how many extreme users exist; the main random-group sample is not touched."""
import collections, glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json, load_personality_subreddits
import prepare_groups as pg
cfg = load_config(); work = abspath(cfg['paths']['work_dir']); runs = os.path.join(work, 'runs')
A = pg.load_profiles(cfg); prof = A.set_index('author'); ps, _ = load_personality_subreddits(cfg)
meta, comments, _, _, _ = pg.load_cache(os.path.join(work, 'cache'), ps, True, abspath(cfg['paths']['comments']))
rows = []
for au, items in comments.items():
    pool = pg.build_pool(items); rows.append({'author': au, 'gender': prof.at[au, 'gender'], 'test_name': prof.at[au, 'test_name'], 'type': prof.at[au, 'type'],
                                              'words': sum(c[3] for c in pool), **{t: prof.at[au, t] for t in TRAITS}})
E = pd.DataFrame(rows); E = E[E.words >= cfg['eligibility']['min_usable_words']].copy(); E['gender'] = E.gender.fillna('(missing)')
P = load_json(glob.glob(os.path.join(work, 'participants', 'participants_*.json'))[0]); part = {u['username'] for u in P['users']}
out = {'eligible_users_all_genders': int(len(E)), 'eligible_by_gender': E.gender.value_counts().to_dict()}
# ---- (a) label source
src = {}
for key, sub in (('truity', E[E.test_name == 'truity']), ('truity|scores', E[(E.test_name == 'truity') & (E['type'] == 'scores')]), ('ipip120', E[E.test_name == 'ipip120']), ('understand myself', E[E.test_name == 'understand myself'])):
    cnt = {g: int((sub.gender == g).sum()) for g in ('m', 'f')}
    src[key] = {'eligible_by_gender': cnt, 'in_current_400': int(sub.author.isin(part).sum()),
                'max_equal_groups_per_gender': {str(k): int(min(cnt.values()) // k) for k in (5, 10, 20)}}
G = [json.loads(l) for l in open(os.path.join(runs, 'main_v1', 'groups_private.jsonl'), encoding='utf-8')]
share = collections.Counter(sum(1 for m in g['members'] if m['test_name'] == 'truity') for g in G)
out['label_source_truity_only'] = {'by_source': src,
    'current_main_groups_by_number_of_truity_members(0..10)': {str(k): share.get(k, 0) for k in range(11)},
    'groups_entirely_truity_in_main': share.get(10, 0),
    'conclusion': 'Restricting to one source cannot be done inside the existing groups: almost no existing group consists only of that source. It requires NEW groups from a smaller pool (a separate, not one-variable, experiment).'}
# ---- (b) extreme groups
ext = {}
for q in (0.10, 0.20, 0.25):
    per = {}
    for t in TRAITS:
        s = E[t].sort_values(); n = int(round(q * len(E))); lo, hi = s.iloc[:n], s.iloc[-n:]
        ind_sd = float(E[t].std(ddof=1))
        per[t] = {'users_per_side': n, 'low_pool_mean': round(float(lo.mean()), 1), 'high_pool_mean': round(float(hi.mean()), 1), 'pool_mean_difference': round(float(hi.mean() - lo.mean()), 1),
                  'individual_sd_all_eligible': round(ind_sd, 1), 'groups_per_side': {'5': n // 5, '10': n // 10}, 'users_in_pools_also_in_main_400': int(E.loc[lo.index.union(hi.index), 'author'].isin(part).sum()),
                  'expected_sd_of_random_group_means_size10': round(ind_sd / 10 ** .5, 1)}
    ext[f'top_and_bottom_{int(q * 100)}pct'] = per
out['extreme_groups'] = {'definition': 'per trait: the lowest and the highest q of eligible users with known gender m/f/t (>=1000 usable words; users with MISSING gender are not in the cache, the earlier audit counted 1,156 eligible users in total, about 2.2 times more), groups formed within one side, non-overlapping inside a trait; the same user may serve different traits',
    'by_quantile': ext,
    'notes': ['Separation between a high group and a low group equals the pool mean difference (the group mean of extreme users stays close to the pool mean).',
              'Group size does not change the expected separation between the two sides, but more users per group average out individual noise in the TEXT signal.',
              'If groups are formed within an extreme pool, the predicted-score task becomes classification (AUC) and needs its own prior definition; the random-group data must not be reused for it.',
              'No selection uses Opus output.']}
json.dump(out, open(os.path.join(runs, 'feasibility_reports.json'), 'w'), indent=1, default=str)
print(json.dumps({k: out[k] for k in ('eligible_users_all_genders', 'eligible_by_gender', 'label_source_truity_only')}, indent=1)[:2600])
for qk, per in ext.items():
    print(qk, {t: (v['users_per_side'], v['groups_per_side'], v['pool_mean_difference']) for t, v in per.items()})
