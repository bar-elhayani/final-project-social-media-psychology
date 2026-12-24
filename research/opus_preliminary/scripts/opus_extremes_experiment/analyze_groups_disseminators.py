"""Metrics for the Opus zero-shot run on the disseminators GROUPS.

"True" scores are z-scores from a zero-shot NLI model on the group's pooled tweets (not a questionnaire),
so this measures agreement of Opus with that model. Per trait: AUC high-vs-low groups (+bootstrap CI),
Pearson/Spearman between Opus and the group z over all groups, mean Opus score per side, and
the inter-trait correlation of the labels vs of Opus (are the five labels one dimension?).

Usage: python3 analyze_groups_disseminators.py --preds <opus_predictions.jsonl> --out <metrics.json>
"""
import argparse, json, random
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
ap = argparse.ArgumentParser(); ap.add_argument('--preds', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
recs = [json.loads(l) for l in open(a.preds, encoding='utf-8')]
rng = random.Random(42)

def auc_ci(y, s, n=2000):
    y, s = np.array(y), np.array(s); vals = []
    for _ in range(n):
        i = np.array([rng.randrange(len(y)) for _ in range(len(y))])
        if len(set(y[i])) == 2: vals.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

res = {'n_groups': len(recs), 'per_trait': {}}
for t in TRAITS:
    z = np.array([r['true_scores'][t] for r in recs]); p = np.array([r['pred_scores'][t] for r in recs])
    sub = [r for r in recs if f'{t.capitalize()}_high' in r['buckets'] or f'{t.capitalize()}_low' in r['buckets']]
    y = [f'{t.capitalize()}_high' in r['buckets'] for r in sub]; ps = [r['pred_scores'][t] for r in sub]
    res['per_trait'][t] = {
        'n_all': len(recs), 'pearson_all': float(pearsonr(z, p)[0]), 'spearman_all': float(spearmanr(z, p)[0]),
        'n_extreme_groups': len(sub), 'n_high': int(sum(y)), 'n_low': int(len(y) - sum(y)),
        'auc_high_vs_low': float(roc_auc_score(y, ps)), 'auc_ci95': auc_ci(y, ps),
        'mean_pred_true_high': float(np.mean([s for s, h in zip(ps, y) if h])),
        'mean_pred_true_low': float(np.mean([s for s, h in zip(ps, y) if not h])),
        'pred_mean_all': float(p.mean()), 'pred_std_all': float(p.std())}
    for typ in ('TRUE', 'FAKE'):
        ss = [r for r in sub if r['username'].split('_')[0] == typ]   # group id starts with TRUE_/FAKE_
        yy = [f'{t.capitalize()}_high' in r['buckets'] for r in ss]
        if len(set(yy)) == 2: res['per_trait'][t][f'auc_{typ.lower()}_groups_only'] = float(roc_auc_score(yy, [r['pred_scores'][t] for r in ss]))
res['macro_pearson'] = float(np.mean([v['pearson_all'] for v in res['per_trait'].values()]))
res['macro_auc'] = float(np.mean([v['auc_high_vs_low'] for v in res['per_trait'].values()]))
Z = np.array([[r['true_scores'][t] for t in TRAITS] for r in recs]); P = np.array([[r['pred_scores'][t] for t in TRAITS] for r in recs])
iu = np.triu_indices(5, 1)
res['mean_abs_inter_trait_corr'] = {'labels_z': float(np.abs(np.corrcoef(Z.T)[iu]).mean()), 'opus': float(np.abs(np.corrcoef(P.T)[iu]).mean())}
res['avg_tokens_in'] = float(np.mean([r.get('tokens_in', 0) for r in recs]))
json.dump(res, open(a.out, 'w'), indent=1, ensure_ascii=False)
for t, v in res['per_trait'].items():
    print(f"{t:18s} AUC={v['auc_high_vs_low']:.2f} CI={v['auc_ci95'][0]:.2f}-{v['auc_ci95'][1]:.2f} pearson={v['pearson_all']:.2f} spearman={v['spearman_all']:.2f}")
print('macro AUC', round(res['macro_auc'], 3), '| macro Pearson', round(res['macro_pearson'], 3), '|', res['mean_abs_inter_trait_corr'])
