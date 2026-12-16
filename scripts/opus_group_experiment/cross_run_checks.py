#!/usr/bin/env python3
"""Cross-run consistency checks over all prepared experiments (private data is read locally, only counts are printed).
  python3 cross_run_checks.py            -> <work_dir>/runs/cross_run_checks.json
Checks: stable group ids/membership vs main_v1; nesting of group sizes (5 in 10 in 20); nesting of comment selections across
word budgets; identical text between prompt/presentation variants; complete vs strict-truncation differences."""
import json, os, sys, collections, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import abspath, load_config, load_json, parse_prompt_block
cfg = load_config(); runs = os.path.join(abspath(cfg['paths']['work_dir']), 'runs')
def load(r):
    return [json.loads(l) for l in open(os.path.join(runs, r, 'groups_private.jsonl'), encoding='utf-8')]
def members(r): return {g['group_id']: frozenset(m['username'] for m in g['members']) for g in load(r)}
def sel(r): return {(g['group_id'], m['username']): m['comment_ids'] for g in load(r) for m in g['members']}
res, ok = {}, True
def rec(k, v, passed=True):
    global ok; ok &= passed; res[k] = {'pass': passed, 'detail': v}; print(('PASS ' if passed else 'FAIL ') + k + ' | ' + str(v))
M = members('main_v1')
# 1 same groups / ids in every size-10 run
for r in sorted(os.listdir(runs)):
    if not os.path.exists(os.path.join(runs, r, 'groups_private.jsonl')): continue
    m = members(r); gs = len(next(iter(m.values())))
    if gs == 10:
        rec(f'group_ids_and_membership_identical_to_main::{r}', f'{len(m)} groups', m == M)
# 2 nesting of sizes
g5, g10, g20 = members('gs5_total1000'), members('main_v1'), members('gs20_total1000')
def nested(small, big): return all(sum(1 for s in small.values() if s <= b) == len(b) // len(next(iter(small.values()))) for b in big.values()) and all(any(s <= b for b in big.values()) for s in small.values())
rec('groups_of_5_nested_in_groups_of_10', f'{len(g5)} -> {len(g10)}', nested(g5, g10))
rec('groups_of_10_nested_in_groups_of_20', f'{len(g10)} -> {len(g20)}', nested(g10, g20))
alls = [u for g in g5.values() for u in g]; rec('same_400_users_in_every_group_size', {'5': len(set(alls)), '10': len(set().union(*g10.values())), '20': len(set().union(*g20.values()))}, set(alls) == set().union(*g10.values()) == set().union(*g20.values()) and len(alls) == 400)
gender = {}
for r in ('gs5_total1000', 'main_v1', 'gs20_total1000'):
    gender[r] = dict(collections.Counter(g['gender'] for g in load(r)))
rec('equal_number_of_male_and_female_groups_per_size', gender, all(len(set(v.values())) == 1 and len(v) == 2 for v in gender.values()))
ids = {r: sorted(members(r)) for r in ('gs5_total1000', 'gs5_wpu100', 'gs20_total1000', 'gs20_wpu100')}
rec('group_ids_stable_between_total_controlled_and_wpu_controlled_runs', 'gs5 and gs20 pairs share ids and membership', members('gs5_total1000') == members('gs5_wpu100') and members('gs20_total1000') == members('gs20_wpu100'))
# 3 nesting of text across word budgets (same user, same group)
S = {r: sel(r) for r in ('main_v1', 'wc250', 'wc500', 'wc1000')}
chain = [('main_v1', 'wc250'), ('wc250', 'wc500'), ('wc500', 'wc1000')]
viol = {f'{a}->{b}': sum(1 for k in S[a] if not set(S[a][k]) <= set(S[b][k])) for a, b in chain}
rec('comment_selection_nested_across_word_budgets', {'users_violating_nesting': viol, 'total_users': len(S['main_v1'])}, all(v == 0 for v in viol.values()))
# 4 same text content between variants of one design factor
def texts(r): return {g['group_id']: sorted(t for _, t in parse_prompt_block(g['prompt'])[0]) for g in load(r)}
T0 = texts('main_v1')
rec('prompt_variant_original_uses_same_comments_as_group_prompt', '', texts('prompt_original_wc100') == T0)
rec('separated_presentation_has_same_comments_as_mixed', '', texts('separated_wc100') == T0)
sw = {r: sum(len(' '.join(x).split()) for x in texts(r).values()) for r in ('main_v1', 'separated_wc100', 'prompt_original_wc100')}
rec('total_words_equal_across_prompt_and_presentation_variants', sw, len(set(sw.values())) == 1)
# 5 sampling variants really differ but keep groups
ov = {}
for r in ('chrono_wc100', 'sampleseed1_wc100', 'sampleseed2_wc100', 'sampleseed3_wc100'):
    s = sel(r); tot = sum(len(v) for v in s.values()); same = sum(len(set(v) & set(S['main_v1'][k])) for k, v in s.items())
    ov[r] = round(same / tot, 3)
rec('sampling_variants_overlap_with_main_comment_fraction', ov, all(v < 0.6 for v in ov.values()))
# 6 complete vs strict truncation
tr = {}
for r in ('main_v1', 'wc250', 'wc500', 'wc1000'):
    P = load(r); ms = [m for g in P for m in g['members']]
    tr[r] = {'users': len(ms), 'complete_words_total': sum(m['complete_words'] for m in ms), 'strict_words_total': sum(m['strict_words'] for m in ms),
             'words_removed_by_strict': sum(m['strict_words_removed'] for m in ms), 'words_added_by_strict': sum(m['strict_words_added'] for m in ms),
             'users_with_a_cut_comment': sum(m['strict_n_cut_comments'] > 0 for m in ms), 'mean_extra_words_per_user_in_complete': round(sum(m['complete_words'] - m['strict_words'] for m in ms) / len(ms), 1)}
rec('complete_vs_strict_truncation_description', tr, True)
ts = {r: sorted(len(' '.join(x).split()) for x in texts(r).values()) for r in ('trunc_wc100',)}
a_, b_ = load('main_v1'), load('trunc_wc100')
same_ids = sum(1 for ga, gb in zip(a_, b_) for ma, mb in zip(ga['members'], gb['members']) if mb['comment_ids'][:len(mb['comment_ids']) - (1 if mb['strict_n_cut_comments'] else 0)] == ma['comment_ids'][:len(mb['comment_ids']) - (1 if mb['strict_n_cut_comments'] else 0)])
rec('truncated_variant_uses_the_same_comments_except_the_cut_end', f'{same_ids}/400 users', same_ids >= 380)
json.dump({'all_passed': ok, 'checks': res}, open(os.path.join(runs, 'cross_run_checks.json'), 'w'), indent=1)
print('ALL PASSED' if ok else 'SOME FAILED')
