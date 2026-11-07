#!/usr/bin/env python3
"""
Validates the extreme-user sample and computes all metrics reported in
docs/opus_zero_shot_extremes_experiment.md.

  python3 analyze_results.py \
      --extremes data/pandora/pandora_extremes_v2.jsonl \
      --profiles data/pandora/author_profiles.csv \
      --inputs   data/pandora/zeroshot_inputs.jsonl \
      --preds    data/pandora/opus_zeroshot_predictions.jsonl \
      --out      results/metrics/opus_zero_shot_extremes_metrics.json

Needs numpy, pandas, scipy, scikit-learn.
"""
import argparse, collections, json, re
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']


def load(path):
    return [json.loads(l) for l in open(path, encoding='utf-8')]


def sample_structure(rows):
    c = collections.Counter(len(r['buckets']) for r in rows)
    slots = sum(len(r['buckets']) for r in rows)
    multi = sum(v for k, v in c.items() if k > 1)
    return {'unique_users': len(rows), 'bucket_slots': slots,
            'users_in_1_bucket': c[1], 'users_in_2_buckets': c[2], 'users_in_3_buckets': c[3],
            'users_in_2plus_buckets': multi,
            'users_with_missing_trait': sum(any(v is None for v in r['true_scores'].values()) for r in rows)}


def extremes_check(rows, profiles):
    """Compare every bucket to the true 25th-place cutoff among all labeled users."""
    A = pd.read_csv(profiles).set_index('author')
    mism = 0
    for r in rows:
        for t in TRAITS:
            a, b = A.loc[r['username'], t], r['true_scores'][t]
            if not ((pd.isna(a) and b is None) or a == b):
                mism += 1
    sel = collections.defaultdict(list)
    for r in rows:
        for b in r['buckets']:
            sel[b].append(r['username'])
    per_bucket, worse_total = {}, 0
    for t in TRAITS:
        pop = A[t].dropna().sort_values()
        for side in ('low', 'high'):
            s = A.loc[sel[f'{t}_{side}'], t]
            if side == 'low':
                cut = pop.iloc[24]; worse = int((s > cut).sum())
            else:
                cut = pop.iloc[-25]; worse = int((s < cut).sum())
            worse_total += worse
            per_bucket[f'{t}_{side}'] = {'n': len(s), 'min': float(s.min()), 'max': float(s.max()),
                                         'true_25th_place_cutoff': float(cut),
                                         'less_extreme_than_cutoff': worse,
                                         'labeled_population': int(len(pop))}
    return {'score_mismatches_vs_author_profiles': mism, 'buckets': per_bucket,
            'slots_less_extreme_than_true_25th_place': worse_total}


def leakage_check(inputs):
    """What the model could see: no labels/buckets; usernames only inside comments."""
    out = {'prompts': len(inputs), 'with_bucket_names': 0, 'with_label_words': 0,
           'with_trait_name_plus_number_in_comments': 0, 'with_username_in_comments': 0}
    for r in inputs:
        txt = r['system'] + '\n' + r['prompt']
        body = r['prompt'].split('\nComments:\n', 1)[1]
        out['with_bucket_names'] += bool(re.search(r'_(low|high)\b', txt))
        out['with_label_words'] += bool(re.search(r'true_scores|ground truth|self.?report', txt, re.I))
        out['with_trait_name_plus_number_in_comments'] += bool(re.search(
            r'(?i)\b(openness|conscientiousness|extraversion|extroversion|agreeableness|neuroticism)\b\W{0,8}\d{1,3}\b', body))
        out['with_username_in_comments'] += r['username'].lower() in body.lower()
    ws = sorted(r['n_words'] for r in inputs)
    out['words_per_user'] = {'min': ws[0], 'median': ws[len(ws) // 2], 'max': ws[-1],
                             'users_below_1000_words': sum(w < 1000 for w in ws)}
    return out


def metrics(recs, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    res, macro = {}, []
    for t in TRAITS:
        pairs = [(r['true_scores'][t], r['pred_scores'][t]) for r in recs if r['true_scores'].get(t) is not None]
        y, p = map(np.array, zip(*pairs))
        sub = [r for r in recs if f'{t}_high' in r['buckets'] or f'{t}_low' in r['buckets']]
        hi = np.array([f'{t}_high' in r['buckets'] for r in sub])
        ps = np.array([r['pred_scores'][t] for r in sub])
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(hi), len(hi))
            if hi[i].min() != hi[i].max():
                boots.append(roc_auc_score(hi[i], ps[i]))
        pr = float(pearsonr(y, p)[0]); macro.append(pr)
        res[t] = {'n_all': int(len(y)), 'pearson_all': pr, 'spearman_all': float(spearmanr(y, p)[0]),
                  'mae_all': float(np.abs(y - p).mean()), 'rmse_all': float(np.sqrt(((y - p) ** 2).mean())),
                  'n_extreme_group': int(len(sub)), 'auc_high_vs_low': float(roc_auc_score(hi, ps)),
                  'auc_ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                  'acc_at_50': float(np.mean((ps > 50) == hi)),
                  'mean_pred_true_high_group': float(ps[hi].mean()), 'mean_pred_true_low_group': float(ps[~hi].mean()),
                  'pred_mean_all': float(p.mean()), 'pred_std_all': float(p.std())}
    allv = [r['true_scores'][t] for r in recs for t in TRAITS if r['true_scores'][t] is not None]
    mae_traits = [res[t]['mae_all'] for t in TRAITS]
    return {'per_trait': res, 'macro_pearson': float(np.mean(macro)),
            'mean_mae_over_traits': float(np.mean(mae_traits)),
            'baseline_constant_50_mae': float(np.mean(np.abs(np.array(allv) - 50))),
            'avg_tokens_in': float(np.mean([r['tokens_in'] for r in recs])),
            'avg_tokens_out': float(np.mean([r['tokens_out'] for r in recs])),
            'outputs_longer_than_bare_json': [r['username'] for r in recs if r['tokens_out'] > 60]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--extremes', required=True); ap.add_argument('--profiles', required=True)
    ap.add_argument('--inputs', required=True); ap.add_argument('--preds', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ext, inp, preds = load(a.extremes), load(a.inputs), load(a.preds)
    report = {'sample': sample_structure(ext), 'extremes_check': extremes_check(ext, a.profiles),
              'leakage_check': leakage_check(inp), 'n_predictions': len(preds),
              'predicted_users_match_sample': {r['username'] for r in preds} == {r['username'] for r in ext},
              'metrics': metrics(preds)}
    json.dump(report, open(a.out, 'w'), indent=2)
    print(json.dumps(report, indent=2))
