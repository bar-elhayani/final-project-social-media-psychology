#!/usr/bin/env python3
"""Where could comments be truncated? Answers the supervisor's question with counts only (no text, no user names).
  python3 truncation_audit.py -> <work_dir>/runs/truncation_audit.json"""
import glob, gzip, json, os, re, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import abspath, load_config, load_json, load_personality_subreddits, parse_prompt_block
cfg = load_config(); work = abspath(cfg['paths']['work_dir']); runs = os.path.join(work, 'runs')
out = {}
# --- 1. ORIGINAL experiment (data already on disk, built by Colab script select_extreme_users.py with MAX_CHARS_PER_COMMENT=1500)
orig_in = [json.loads(l) for l in open(abspath('data/pandora/zeroshot_inputs.jsonl'), encoding='utf-8')]
L = np.array([len(t) for r in orig_in for _, t in parse_prompt_block(r['prompt'])[0]])
w = np.array([r['n_words'] for r in orig_in])
ext = [json.loads(l) for l in open(abspath('data/pandora/pandora_extremes_v2.jsonl'), encoding='utf-8')]
SL = np.array([len(t) for e in ext for t in e['texts']])
out['original_experiment'] = {
    'upstream_rule': 'select_extreme_users.py cuts every stored comment at 1,500 characters (t[:1500], not at a word boundary) and stops adding comments when a user reaches 30,000 characters',
    'final_prompt_rule': 'build_zero_shot_prompts.py adds WHOLE comments in a seeded random order until >= 1,000 words (never cuts at this step)',
    'users': len(orig_in), 'comments_in_final_prompts': int(len(L)),
    'comments_at_exactly_1500_chars_in_final_prompts': int((L == 1500).sum()), 'share_pct': round(100 * float((L == 1500).mean()), 2),
    'stored_comments_total': int(len(SL)), 'stored_comments_at_exactly_1500_chars': int((SL == 1500).sum()), 'stored_share_pct': round(100 * float((SL == 1500).mean()), 2),
    'words_per_user_final_prompt': {'min': int(w.min()), 'median': float(np.median(w)), 'max': int(w.max()), 'users_below_1000': int((w < 1000).sum()), 'mean_overshoot_above_1000_words': round(float(np.mean(np.maximum(w - 1000, 0))), 1)},
    'words_lost_to_truncation': 'cannot be measured exactly: the cut text was discarded upstream and is not stored. Lower bound from the new cache below.'}
# --- 2. what the ORIGINAL 1,500-character rule would do to the NEW experiment's participants (usable text pool, personality subreddits excluded)
P = load_json(glob.glob(os.path.join(work, 'participants', 'participants_*.json'))[0])
users = {u['username'] for u in P['users']}
ps, _ = load_personality_subreddits(cfg)
n = lost = longn = 0; words_total = 0; seen = collections.defaultdict(set); lens = []
for part in sorted(glob.glob(os.path.join(work, 'cache', 'part_*.jsonl.gz'))):
    for line in gzip.open(part, 'rt', encoding='utf-8'):
        r = json.loads(line)
        if r['a'] not in users or r['s'].lower() in ps or r['x'] in seen[r['a']]: continue
        seen[r['a']].add(r['x']); n += 1; words_total += r['w']; lens.append(len(r['x']))
        if len(r['x']) > 1500:
            longn += 1; lost += r['w'] - len(r['x'][:1500].split())
lens = np.array(lens)
out['original_1500_char_rule_applied_to_new_participants_pool'] = {
    'usable_comments': n, 'comments_longer_than_1500_chars': longn, 'share_pct': round(100 * longn / n, 2),
    'words_that_would_be_removed': int(lost), 'share_of_all_words_pct': round(100 * lost / words_total, 2),
    'comment_length_chars_percentiles_50_90_99': [int(x) for x in np.percentile(lens, [50, 90, 99])]}
# --- 3. NEW experiment
rows = {}
for r in sorted(os.listdir(runs)):
    p = os.path.join(runs, r, 'groups_private.jsonl')
    if not os.path.exists(p): continue
    G = [json.loads(l) for l in open(p, encoding='utf-8')]
    ms = [m for g in G for m in g['members']]
    cut = sum(m['strict_n_cut_comments'] for m in ms)
    man = load_json(os.path.join(runs, r, 'run_manifest.json'))
    handled = man['config']['sampling']['text_handling']
    tot_w = sum(m['words'] for m in ms)
    rows[r] = {'rule': handled, 'comments_in_prompts': sum(m['n_comments'] for m in ms), 'users': len(ms),
               'comments_cut_in_prompts': cut if handled == 'truncate' else 0,
               'words_removed_vs_complete_selection': sum(m['strict_words_removed'] for m in ms) if handled == 'truncate' else 0,
               'if_strict_truncation_were_used': {'comments_cut': cut, 'words_removed': sum(m['strict_words_removed'] for m in ms), 'words_added': sum(m['strict_words_added'] for m in ms),
                                                  'users_with_cut': sum(m['strict_n_cut_comments'] > 0 for m in ms)},
               'actual_words_total': tot_w, 'mean_words_per_user': round(tot_w / len(ms), 1)}
out['new_experiment_by_run'] = rows
out['new_experiment_upstream'] = 'No truncation upstream: the cache stores whole stripped comments; whole-comment selection never cuts; only the strict variant cuts (the last comment of a user, at a word boundary).'
json.dump(out, open(os.path.join(runs, 'truncation_audit.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'new_experiment_by_run'}, indent=1)); print({r: (v['rule'], v['comments_cut_in_prompts'], v['if_strict_truncation_were_used']['words_removed']) for r, v in rows.items() if r in ('main_v1', 'wc1000', 'trunc_wc100', 'trunc_wc1000')})
