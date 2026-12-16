#!/usr/bin/env python3
"""Analyse FILLED annotation CSVs (not used until annotators finish). numpy only.
  python3 human_agreement.py --sample-dir <.../human_validation/main_v1_v1> [--opus-preds preds.jsonl] [--out result.json]"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json
from evaluate_groups import pearson, spearman, mae, rmse, fisher_ci
ap = argparse.ArgumentParser(); ap.add_argument('--sample-dir', required=True); ap.add_argument('--opus-preds'); ap.add_argument('--out'); a = ap.parse_args()
S = load_json(os.path.join(a.sample_dir, 'sample_private.json')); cfg = load_config()
refs = {r['group_id']: r for r in load_json(os.path.join(abspath(cfg['paths']['work_dir']), 'runs', S['run'], 'group_reference_scores.json'))}
def read(ann):
    d = {}
    for r in csv.DictReader(open(os.path.join(a.sample_dir, f'annotator_{ann}', 'annotations.csv'), encoding='utf-8')):
        gid = S['blind_codes'][ann][r['group_code']]
        ins = r['insufficient_evidence_0_1'].strip() == '1'
        v = r['rating_0_100'].strip(); d[(gid, r['trait'])] = (None if ins or v == '' else float(v), ins)
    return d
A, B = read('A'), read('B')
if not any(v[0] is not None for v in A.values()) or not any(v[0] is not None for v in B.values()): sys.exit('annotation files are empty: nothing to analyse (no values were invented)')
opus = {}
if a.opus_preds:
    for l in open(a.opus_preds, encoding='utf-8'):
        r = json.loads(l); opus[r['username']] = r['pred_scores']
def icc21(x, y):
    d = np.column_stack([x, y]); n, k = d.shape; gm = d.mean(); msr = k * ((d.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((d.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))
out = {'per_trait': {}}
for t in TRAITS:
    gids = sorted({g for g, tt in A if tt == t}); ok = [g for g in gids if A[(g, t)][0] is not None and B[(g, t)][0] is not None]
    x = np.array([A[(g, t)][0] for g in ok]); y = np.array([B[(g, t)][0] for g in ok]); h = (x + y) / 2; ref = np.array([refs[g][t] for g in ok])
    fa = np.array([A[(g, t)][1] for g in gids]); fb = np.array([B[(g, t)][1] for g in gids]); po = float(np.mean(fa == fb)); pe = fa.mean() * fb.mean() + (1 - fa.mean()) * (1 - fb.mean())
    e = {'n_groups_rated_by_both': len(ok), 'insufficient_flag_by_A': int(fa.sum()), 'insufficient_flag_by_B': int(fb.sum()), 'insufficient_kappa': float((po - pe) / (1 - pe)) if pe < 1 else None,
         'annotators': {'pearson': pearson(x, y), 'spearman': spearman(x, y), 'mae': mae(x, y), 'icc2_1': icc21(x, y) if len(ok) > 3 else None},
         'human_mean_vs_reference': {'pearson': pearson(h, ref), 'pearson_ci95': fisher_ci(pearson(h, ref), len(ok)), 'spearman': spearman(h, ref), 'mae': mae(h, ref), 'rmse': rmse(h, ref)}}
    if opus:
        oo = [g for g in ok if g in opus]; o = np.array([opus[g][t] for g in oo]); r2 = np.array([refs[g][t] for g in oo]); h2 = np.array([(A[(g, t)][0] + B[(g, t)][0]) / 2 for g in oo])
        e['same_groups_opus_vs_reference'] = {'n': len(oo), 'pearson': pearson(o, r2), 'mae': mae(o, r2)}; e['same_groups_human_vs_opus'] = {'pearson': pearson(h2, o), 'mae': mae(h2, o)}
    out['per_trait'][t] = e
p = a.out or os.path.join(a.sample_dir, 'human_agreement_results.json'); json.dump(out, open(p, 'w'), indent=1); print('written', p)
