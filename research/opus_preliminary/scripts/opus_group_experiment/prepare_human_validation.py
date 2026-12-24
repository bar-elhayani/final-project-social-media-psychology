#!/usr/bin/env python3
"""Prepare (NOT fill) the blind human-annotation packets.
  python3 prepare_human_validation.py [--run-name main_v1] [--n-groups 20] [--seed 42]
Output (private, git-ignored): <work_dir>/human_validation/<run>_v1/{sample_private.json, annotator_A/, annotator_B/}"""
import argparse, json, os, random, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, ROOT, abspath, load_config, parse_prompt_block
ap = argparse.ArgumentParser(); ap.add_argument('--run-name', default='main_v1'); ap.add_argument('--n-groups', type=int, default=20); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--overwrite', action='store_true')
a = ap.parse_args(); cfg = load_config(); work = abspath(cfg['paths']['work_dir'])
out = os.path.join(work, 'human_validation', f'{a.run_name}_v1')
if os.path.exists(out) and not a.overwrite: sys.exit(f'exists: {out} (nothing changed)')
G = [json.loads(l) for l in open(os.path.join(work, 'runs', a.run_name, 'groups_private.jsonl'), encoding='utf-8')]
rng = random.Random(f'{a.seed}-human'); per = a.n_groups // 2
pick = {g: rng.sample(sorted(x['group_id'] for x in G if x['gender'] == g), per) for g in ('m', 'f')}
sample = pick['m'] + pick['f']
codes = {}
defs = ("Trait definitions:\n- openness: openness to experience (curiosity, imagination, interest in new ideas and experiences)\n- conscientiousness: organization, responsibility, self-discipline, carefulness\n"
        "- extraversion: sociability, assertiveness, energy in social situations\n- agreeableness: cooperation, kindness, trust and consideration toward others\n- neuroticism: tendency toward negative emotion, anxiety and emotional instability\n")
os.makedirs(out, exist_ok=True)
for ann in ('A', 'B'):
    r = random.Random(f'{a.seed}-human-{ann}'); order = sample[:]; r.shuffle(order)
    codes[ann] = {f'H{i + 1:02d}': gid for i, gid in enumerate(order)}
    d = os.path.join(out, f'annotator_{ann}'); os.makedirs(d, exist_ok=True)
    byid = {g['group_id']: g for g in G}
    with open(os.path.join(d, 'packet.md'), 'w', encoding='utf-8') as f:
        f.write(f'# Annotation packet, annotator {ann}\n\nRead the protocol first. Each block below is the writing of a group of {len(G[0]["members"])} anonymous people, mixed together.\n'
                f'Rate the AVERAGE of the group for each trait on a 0-100 scale (50 = average adult).\n\n{defs}\n')
        for code, gid in codes[ann].items():
            coms, _ = parse_prompt_block(byid[gid]['prompt'])
            f.write(f'\n\n---\n\n## {code}\n\n' + '\n\n'.join(f'[{n}] {t}' for n, t in coms) + '\n')
    with open(os.path.join(d, 'annotations.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['group_code', 'trait', 'rating_0_100', 'confidence_1_5', 'insufficient_evidence_0_1', 'evidence_quote_max_25_words', 'notes'])
        for code in codes[ann]:
            for t in TRAITS: w.writerow([code, t, '', '', '', '', ''])
json.dump({'run': a.run_name, 'seed': a.seed, 'groups_by_gender': {g: len(v) for g, v in pick.items()}, 'blind_codes': codes, 'note': 'PRIVATE: maps blind codes to experiment group ids'}, open(os.path.join(out, 'sample_private.json'), 'w'), indent=1)
print(f'prepared {len(sample)} groups ({per} m + {per} f) for 2 annotators in {out}; no annotation was made')
