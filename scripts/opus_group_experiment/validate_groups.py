#!/usr/bin/env python3
"""Step 3: validate a prepared run BEFORE any LLM is called. Writes validation_report.json into the run directory.
  python3 validate_groups.py [--run-name main_v1] [--config ...] [--skip-rescan]
Private data (user names) is read only locally and is never printed."""
import argparse, collections, csv, json, os, re, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (TRAITS, abspath, load_config, load_json, load_original_constants, load_personality_subreddits,
                    load_prompt_template, n_words, collapse_ws, render_user_prompt, parse_prompt_block)

ap = argparse.ArgumentParser()
ap.add_argument('--config'); ap.add_argument('--run-name', default='main_v1'); ap.add_argument('--skip-rescan', action='store_true')
a = ap.parse_args()
cfg = load_config(a.config)
run = os.path.join(abspath(cfg['paths']['work_dir']), 'runs', a.run_name)
man = load_json(os.path.join(run, 'run_manifest.json')); rcfg = man['config']
P = [json.loads(l) for l in open(os.path.join(run, 'groups_private.jsonl'), encoding='utf-8')]
I = [json.loads(l) for l in open(os.path.join(run, 'group_zeroshot_inputs.jsonl'), encoding='utf-8')]
R = load_json(os.path.join(run, 'group_reference_scores.json'))
prof = pd.read_csv(abspath(rcfg['paths']['profiles'])).set_index('author')
gs = man['resolved_parameters']['group_size']; wpu = man['resolved_parameters']['words_per_user']
exp_groups = man['expected_groups']
checks, warns = {}, []
def texts_of(prompt): return [t for _, t in parse_prompt_block(prompt)[0]]
def chk(name, ok, detail): checks[name] = {'pass': bool(ok), 'detail': detail}; print(('PASS ' if ok else 'FAIL ') + name + ' | ' + str(detail))

# 1-4 structure
chk('1_group_count', len(P) == exp_groups == len(I) == len(R), f'{len(P)} groups (expected {exp_groups})')
chk('2_unique_users_per_group', all(len({m['username'] for m in g['members']}) == gs == g['n_users'] for g in P), f'{gs} unique users in every group')
gc = collections.Counter(g['gender'] for g in P)
chk('3_groups_per_gender', all(v == exp_groups // len(rcfg['eligibility']['main_genders']) for v in gc.values()) and len(gc) == 2, dict(gc))
allu = [m['username'] for g in P for m in g['members']]
ug = collections.Counter(prof.loc[allu, 'gender'])
chk('4_no_user_in_two_groups', len(allu) == len(set(allu)), f'{len(allu)} memberships, {len(set(allu))} distinct users; genders {dict(ug)}')
gender_ok = all(prof.at[m['username'], 'gender'] == g['gender'] for g in P for m in g['members']); chk('4b_group_gender_pure_and_from_profile', gender_ok, 'all members have the stated gender in author_profiles (no is_female_pred used)')

# 5 reference scores
bad = 0
for g in P:
    ref = np.array([[prof.at[m['username'], t] for t in TRAITS] for m in g['members']], float)
    if np.isnan(ref).any() or (ref < 0).any() or (ref > 100).any(): bad += 1
    if not np.allclose(ref.mean(0), [g['reference_scores'][t] for t in TRAITS]): bad += 1
    r2 = next(r for r in R if r['group_id'] == g['group_id'])
    if not np.allclose([r2[t] for t in TRAITS], ref.mean(0)): bad += 1
chk('5_reference_scores', bad == 0, 'equal-weight mean of the 5 traits of the members, all in [0,100], no NaN, file matches recomputation')

# 6 prompt contamination
leak_terms = collections.Counter(); names_in = 0; meta_in = 0
sysd = {i['system'] for i in I}
for g, i in zip(P, I):
    txt = i['prompt'].lower()
    for m in g['members']:
        u = m['username'].lower()
        if (len(u) >= 6 and u in txt) or (4 <= len(u) < 6 and re.search(r'(?<![a-z0-9_])' + re.escape(u) + r'(?![a-z0-9_])', txt)) or re.search(r'u/' + re.escape(u), txt): names_in += 1
    if i['true_scores'] or i['buckets'] or not re.fullmatch(r'grp\d+_\d{3}', i['username']): meta_in += 1
    for pat, nm in ((r'\b(male|female)\b', 'gender_word_in_template_or_text'),):
        pass
orig = load_original_constants(); lk = orig['LEAK']
leak_hits = sum(1 for i in I for c in texts_of(i['prompt']) if lk.search(c))
ps, _ = load_personality_subreddits(rcfg)
# gender / source labels in the template text itself
tmpl_sys, tmpl_user = load_prompt_template(man['prompt_template'])
tmpl_has = [w for w in ('gender', ' male', 'female', 'truity', 'ipip', 'hexaco', 'pandora', 'reddit user') if w in (tmpl_sys + tmpl_user).lower()]
chk('6_prompt_contamination', names_in == 0 and meta_in == 0 and leak_hits == (0 if rcfg['text_cleaning']['apply_original_leak_regex'] else leak_hits) and not [w for w in tmpl_has if w not in ('reddit user',)],
    {'username_mentions': names_in, 'inputs_with_scores_or_buckets_or_nonopaque_id': meta_in, 'leak_regex_hits_in_comments': leak_hits, 'gender_or_source_words_in_template': tmpl_has,
     'note': 'scores/gender/usernames only in groups_private.jsonl and group_reference_scores.json, never in group_zeroshot_inputs.jsonl'})

# 7 words
gw = np.array([g['actual_words'] for g in P]); uw = np.array([m['words'] for g in P for m in g['members']])
# recount words from the prompt text itself
rec = [sum(n_words(c) for c in texts_of(i['prompt'])) for i in I]
cnt_ok = all(r == g['actual_words'] for r, g in zip(rec, P))
share = np.array([m['words'] / g['actual_words'] for g in P for m in g['members']])
below = int(sum(m['below_tolerance'] for g in P for m in g['members']))
tiers = dict(collections.Counter(m['tier'] for g in P for m in g['members']))
lo, hi = wpu * (1 - rcfg['sampling']['overshoot_tolerance']), wpu * (1 + rcfg['sampling']['overshoot_tolerance'])
outside = int(((uw < lo) | (uw > hi)).sum())
words = {'target_per_group': gs * wpu, 'group_min': int(gw.min()), 'group_median': float(np.median(gw)), 'group_max': int(gw.max()),
         'user_min': int(uw.min()), 'user_median': float(np.median(uw)), 'user_mean': float(uw.mean()), 'user_max': int(uw.max()),
         'max_user_share_of_group': float(share.max()), 'min_user_share_of_group': float(share.min()), 'ideal_share': 1 / gs,
         'users_outside_tolerance_band': outside, 'users_below_tolerance': below, 'sampling_tiers': tiers,
         'comments_per_group_median': float(np.median([g['n_comments'] for g in P])), 'comments_per_user_median': float(np.median([m['n_comments'] for g in P for m in g['members']]))}
words['shortfall_users_detail'] = [{'group': g['group_id'], 'words': m['words'], 'pool_words': m['pool_words'], 'tier': m['tier']} for g in P for m in g['members'] if m['below_tolerance']]
chk('7_word_counts_and_balance', cnt_ok and uw.min() > 0, words)
if below: warns.append(f'{below} users have less text than the budget allows (usable text after the leak/user-name filters is too short); groups are NOT changed')
if outside: warns.append(f'{outside} users outside the +-{rcfg["sampling"]["overshoot_tolerance"]:.0%} word band: only possible through sampling tier 2 (very long comments); see tiers {tiers}')
by_gender_words = {gg: float(np.mean([g['actual_words'] for g in P if g['gender'] == gg])) for gg in gc}
words['mean_group_words_by_gender'] = by_gender_words

# 8 text cleaning vs protocol (independent re-scan of the raw CSV for the selected comment ids)
ids = {m['username']: set(m['comment_ids']) for g in P for m in g['members']}
want = {cid: u for u, s in ids.items() for cid in s}
if not a.skip_rescan:
    found = {}; other_author_rows = 0; bad_rows = collections.Counter(); seen_text = collections.defaultdict(set); dup = 0
    for ch in pd.read_csv(abspath(rcfg['paths']['comments']), usecols=['author', 'body', 'subreddit', 'lang', 'id'], chunksize=500000, dtype=str, keep_default_na=False):
        sub = ch[ch['id'].isin(want)]
        for r in sub.itertuples():
            u = want[r.id]
            if r.author == u: found.setdefault(r.id, []).append((r.author, collapse_ws(r.body.strip()), r.subreddit, r.lang))
            else: other_author_rows += 1
    miss = len(want) - len(found)
    # text in prompts must equal the raw text of the selected comments (as multiset)
    mism = 0
    for g, i in zip(P, I):
        pt = sorted(texts_of(i['prompt']))
        # comment ids are not unique in the raw file: every prompt text must be one of the raw bodies of that user's rows with that id
        cand = {t[1] for m in g['members'] for c in m['comment_ids'] for t in found.get(c, [])}
        n_exp = sum(m['n_comments'] for m in g['members'])
        if man.get('truncation_rule', 'complete') == 'truncate':
            okset = lambda t: any(c == t or c.startswith(t + ' ') for c in cand)  # noqa: E731
            if len(pt) != n_exp or not all(okset(t) for t in pt): mism += 1
        elif len(pt) != n_exp or not set(pt) <= cand: mism += 1
        # rule checks only on the raw rows that ARE the text shown in the prompt (comment ids may be shared by several rows)
        pset, trunc = set(pt), man.get('truncation_rule', 'complete') == 'truncate'
        for m in g['members']:
            for cid in m['comment_ids']:
                for au, text, sr, lang in found.get(cid, []):
                    if not (text in pset or (trunc and any(text.startswith(x + ' ') for x in pset))): continue
                    shown = text if text in pset else next(x for x in pset if text.startswith(x + ' '))
                    if au != m['username']: bad_rows['author_mismatch'] += 1
                    if lang != 'en': bad_rows['not_english'] += 1
                    if text.strip().lower() in ('[deleted]', '[removed]', ''): bad_rows['deleted_removed_empty'] += 1
                    if n_words(text) < rcfg['text_cleaning']['min_words_per_comment']: bad_rows['under_min_words'] += 1
                    if sr.lower() in ps and rcfg['text_cleaning']['exclude_personality_subreddits']: bad_rows['personality_subreddit'] += 1
                    if rcfg['text_cleaning']['apply_original_leak_regex'] and lk.search(shown): bad_rows['original_leak_regex'] += 1
        # same-user duplicates: an id may be selected twice only if the raw file holds two DIFFERENT texts under that id
        for m in g['members']:
            for cid, k in collections.Counter(m['comment_ids']).items():
                if k > len({t[1] for t in found.get(cid, [])}): bad_rows['duplicate_same_user'] += 1
    miss = len(want) - len(found)
    chk('8_text_cleaning_matches_protocol', miss == 0 and not bad_rows and mism == 0,
        {'selected_comments': len(want), 'not_found_in_raw_file': miss, 'violations': dict(bad_rows), 'prompts_whose_text_not_found_in_raw_rows': mism,
         'raw_rows_with_same_id_other_author': other_author_rows,
         'rules': 'en; not deleted/removed/empty; >=5 words; no personality subreddit (41); no same-user duplicates; original leak regex; type!=description'})
    checks.setdefault('_note', {'pass': None, 'detail': f'raw rows sharing a selected comment id but belonging to another author: {other_author_rows} (ids are not globally unique in PANDORA; matching is therefore done on (author, id))'})
    desc = sum(1 for u in ids if prof.at[u, 'type'] == 'description')
    full = sum(1 for u in ids if prof.loc[u, TRAITS].isna().any())
    chk('8b_participants_eligibility', desc == 0 and full == 0, {'label_type_description': desc, 'incomplete_big_five': full})
else:
    checks['8_text_cleaning_matches_protocol'] = {'pass': None, 'detail': 'skipped'}

# 9 prompts valid
comp_sys, comp_user = load_prompt_template(man['prompt_template'])
okp = True; issues = []
for g, i in zip(P, I):
    pre = render_user_prompt(comp_user, gs, '').rstrip()
    coms, persons = parse_prompt_block(i['prompt']); ncom = len(coms)
    if [n for n, _ in coms] != list(range(1, ncom + 1)): okp = False; issues.append('comment_numbering')
    if man.get('presentation', 'mixed') == 'separated':
        if len(persons) != gs or sorted(len(p) for p in persons) != sorted(m['n_comments'] for m in g['members']): okp = False; issues.append('person_sections')
    elif persons: okp = False; issues.append('unexpected_person_sections')
    if i['system'] != comp_sys: okp = False; issues.append('system_differs')
    if '{comments}' in i['prompt'] or '{group_size}' in i['prompt']: okp = False; issues.append('unfilled_placeholder')
    if not i['prompt'].startswith(render_user_prompt(comp_user, gs, '').split('\n')[0]): okp = False; issues.append('header_differs')
    if ncom != g['n_comments']: okp = False; issues.append('comment_count_mismatch')
for r in I: json.dumps(r)
chk('9_prompts_valid', okp and len({i['username'] for i in I}) == len(I), {'issues': sorted(set(issues)), 'prompt_chars_median': int(np.median([g['prompt_chars'] for g in P])), 'prompt_chars_max': max(g['prompt_chars'] for g in P), 'runner_fields_present': all({'username', 'buckets', 'true_scores', 'system', 'prompt'} <= set(i) for i in I)})
# template diff vs original
os_, ou_ = load_prompt_template(abspath(rcfg['prompt']['templates']['original']))
import difflib
diff = [l for l in difflib.unified_diff(ou_.splitlines(), comp_user.splitlines(), lineterm='', n=0) if not l.startswith(('---', '+++', '@@'))]
orig_ok = (os_ == orig['SYSTEM']) and (ou_ == orig['USER'].format(comments='{comments}'))
checks['9b_template_diff_vs_original'] = {'original_prompt_file_equals_original_build_script': orig_ok, 'system_prompt_identical': os_ == comp_sys, 'changed_lines': diff}
print('template diff vs original:', *diff, sep='\n  ')

# 10 variation of group scores
def stats(rows):
    out = {}
    for t in TRAITS:
        v = np.array([r[t] for r in rows]); out[t] = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)), 'min': float(v.min()), 'max': float(v.max()), 'range': float(v.max() - v.min())}
    return out
V = {'all': stats(R), **{g: stats([r for r in R if r['gender'] == g]) for g in gc}}
ind = prof.loc[allu, TRAITS]; ind_sd = {t: float(ind[t].std(ddof=1)) for t in TRAITS}
V['individual_sd_of_the_400'] = ind_sd
V['expected_sd_if_random_groups'] = {t: float(ind_sd[t] / np.sqrt(gs)) for t in TRAITS}
chk('10_group_score_variation', all(V['all'][t]['sd'] > 0 for t in TRAITS), {t: {k: round(v, 1) for k, v in V['all'][t].items()} for t in TRAITS})
n = len(R); rcrit = float(np.tanh(1.96 / np.sqrt(n - 3))); n2 = n // 2; rcrit_half = float(np.tanh(1.96 / np.sqrt(n2 - 3)))
power = {'n_groups_all': n, 'smallest_|r|_significant_at_.05_two_sided_all': round(rcrit, 3), 'n_groups_per_gender': n2, 'smallest_|r|_significant_per_gender': round(rcrit_half, 3),
         'sd_ratio_groups_vs_individuals': {t: round(V['all'][t]['sd'] / ind_sd[t], 2) for t in TRAITS},
         'interpretation': 'Random grouping shrinks the SD of the target by about 1/sqrt(group size) (about 0.32 for 10). Pearson r is scale-free, so a smaller SD does not '
                           'by itself reduce r, but with only 40 (20 per gender) groups the confidence interval is wide; only fairly large correlations are detectable. Groups were NOT altered to increase variation.'}
print('power:', power)

# extra diagnostics (informational)
srcR2 = {}
S = pd.DataFrame([{'gender': g['gender'], **{t: g['reference_scores'][t] for t in TRAITS}} for g in P])
for t in TRAITS:
    g1 = S[S.gender == 'm'][t]; g2 = S[S.gender == 'f'][t]
    srcR2[t] = {'mean_m': float(g1.mean()), 'mean_f': float(g2.mean()), 'diff_m_minus_f': float(g1.mean() - g2.mean())}
selfdis = re.compile(r"\b(i am|i'm|as a|im) (a )?(\d{2} ?(year old )?)?(male|female|man|woman|guy|girl|dude|mom|dad|mother|father)\b|\b(my (wife|husband|girlfriend|boyfriend))\b", re.I)
sd_n = sum(1 for i in I for c in texts_of(i['prompt']) if selfdis.search(c))
sd_g = collections.Counter(g['gender'] for g, i in zip(P, I) for c in texts_of(i['prompt']) if selfdis.search(c))
extra = {'gender_difference_of_group_means_descriptive_only': srcR2, 'comments_with_possible_gender_self_disclosure_or_partner_mention': int(sd_n), 'by_group_gender': dict(sd_g),
         'note': 'Gender is not given to the model, but the text can reveal it; the model could in principle exploit that. Informational only, comments were not edited.'}
rep = {'run': a.run_name, 'checks': checks, 'words': words, 'variation': V, 'power': power, 'extra': extra, 'warnings': warns,
       'all_passed': all(c['pass'] for c in checks.values() if isinstance(c, dict) and c.get('pass') is not None)}
json.dump(rep, open(os.path.join(run, 'validation_report.json'), 'w'), indent=1)
print('ALL PASSED' if rep['all_passed'] else 'SOME CHECKS FAILED', '| warnings:', warns)
