#!/usr/bin/env python3
"""Step 4 (run only AFTER Opus predictions exist): evaluate group-level predictions. numpy only, no AUC.
  python3 evaluate_groups.py --predictions <preds.jsonl from run_opus_cli.py> [--run-name main_v1] [--out results.json]
Predictions: runner JSONL, field `username` = opaque group id, `pred_scores` = {trait: 0..100}.
Reference scores and gender are joined from the private run files by group id. Nothing is simulated."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json


def ranks(x):
    x = np.asarray(x, float); order = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[order] = np.arange(len(x))
    for v in np.unique(x):                      # average ranks for ties
        m = x == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r + 1


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0: return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y): return pearson(ranks(x), ranks(y))
def mae(y, p): return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))
def rmse(y, p): return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def fisher_ci(r, n, z=1.959964):
    if not np.isfinite(r) or n < 4 or abs(r) >= 1: return [float('nan')] * 2
    c = np.arctanh(r); se = 1 / np.sqrt(n - 3)
    return [float(np.tanh(c - z * se)), float(np.tanh(c + z * se))]


def boot_ci(idx_strata, stat, reps, seed):
    """Percentile bootstrap over GROUPS (the unit of analysis), resampling within strata (gender)."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in idx_strata])
        v = stat(idx)
        if np.isfinite(v): out.append(v)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))] if len(out) > reps * 0.5 else [float('nan')] * 2


def metrics(Y, Pm, idx_strata, reps, seed, with_ci=True):
    """Y, Pm: (n_groups, 5). Per-trait and macro averages."""
    res = {}
    for j, t in enumerate(TRAITS):
        y, p = Y[:, j], Pm[:, j]; n = len(y); r = pearson(y, p)
        d = {'n': n, 'pearson': r, 'spearman': spearman(y, p), 'mae': mae(y, p), 'rmse': rmse(y, p),
             'pred_sd': float(p.std(ddof=1)) if n > 1 else float('nan'), 'true_sd': float(y.std(ddof=1)) if n > 1 else float('nan')}
        if with_ci and n >= 4:
            d['pearson_ci95_fisher'] = fisher_ci(r, n)
            d['pearson_ci95_bootstrap'] = boot_ci(idx_strata, lambda i: pearson(y[i], p[i]), reps, seed + j)
            d['spearman_ci95_bootstrap'] = boot_ci(idx_strata, lambda i: spearman(y[i], p[i]), reps, seed + 10 + j)
            d['mae_ci95_bootstrap'] = boot_ci(idx_strata, lambda i: mae(y[i], p[i]), reps, seed + 20 + j)
            d['rmse_ci95_bootstrap'] = boot_ci(idx_strata, lambda i: rmse(y[i], p[i]), reps, seed + 30 + j)
        res[t] = d
    mac = {k: float(np.nanmean([res[t][k] for t in TRAITS])) for k in ('pearson', 'spearman', 'mae', 'rmse')}
    if with_ci and Y.shape[0] >= 4:
        def macro(fn): return lambda i: float(np.nanmean([fn(Y[i, j], Pm[i, j]) for j in range(5)]))
        for k, fn in (('pearson', pearson), ('spearman', spearman), ('mae', mae), ('rmse', rmse)):
            mac[k + '_ci95_bootstrap'] = boot_ci(idx_strata, macro(fn), reps, seed + 40)
    return {'per_trait': res, 'macro': mac}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions', required=True); ap.add_argument('--config'); ap.add_argument('--run-name', default='main_v1')
    ap.add_argument('--run-root'); ap.add_argument('--out'); ap.add_argument('--boot-reps', type=int, default=2000); ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    cfg = load_config(a.config); run = os.path.join(a.run_root or os.path.join(abspath(cfg['paths']['work_dir']), 'runs'), a.run_name)
    refs = {r['group_id']: r for r in load_json(os.path.join(run, 'group_reference_scores.json'))}
    base = load_json(os.path.join(run, 'baseline_constants.json'))
    preds, bad = {}, []
    for line in open(a.predictions, encoding='utf-8'):
        if not line.strip(): continue
        r = json.loads(line); gid = r.get('username'); ps = r.get('pred_scores')
        if gid not in refs: bad.append(('unknown_group_id', gid)); continue
        if not isinstance(ps, dict) or any(t not in ps or ps[t] is None or not np.isfinite(float(ps[t])) for t in TRAITS): bad.append(('missing_or_invalid_scores', gid)); continue
        preds[gid] = [float(ps[t]) for t in TRAITS]
    ids = sorted(g for g in refs if g in preds)
    missing = sorted(set(refs) - set(preds))
    if not ids: sys.exit('no valid predictions found')
    Y = np.array([[refs[g][t] for t in TRAITS] for g in ids]); Pm = np.array([preds[g] for g in ids]); gen = np.array([refs[g]['gender'] for g in ids])
    out = {'run': a.run_name, 'predictions_file': os.path.basename(a.predictions), 'n_groups_expected': len(refs), 'n_groups_evaluated': len(ids),
           'missing_groups': len(missing), 'invalid_rows': len(bad),
           'complete': len(missing) == 0 and not bad, 'bootstrap': {'reps': a.boot_reps, 'seed': a.seed, 'unit': 'group, resampled within gender'},
           'note': 'MAE/RMSE are on the 0-100 scale. No AUC. With few groups the CIs are wide; Spearman is shown alongside Pearson.'}
    strata = lambda m: [np.where(gen[m] == g)[0] for g in sorted(set(gen[m]))]  # noqa: E731
    allm = np.ones(len(ids), bool)
    out['all_groups'] = metrics(Y, Pm, strata(allm), a.boot_reps, a.seed)
    for g in sorted(set(gen)):
        m = gen == g; out[f'gender_{g}'] = metrics(Y[m], Pm[m], [np.arange(m.sum())], a.boot_reps, a.seed)
    # baselines: constants fixed BEFORE seeing evaluation targets
    def const_metrics(vec_by_group):
        C = np.array([vec_by_group(g) for g in ids])
        return {t: {'mae': mae(Y[:, j], C[:, j]), 'rmse': rmse(Y[:, j], C[:, j])} for j, t in enumerate(TRAITS)} | \
               {'macro': {'mae': float(np.mean([mae(Y[:, j], C[:, j]) for j in range(5)])), 'rmse': float(np.mean([rmse(Y[:, j], C[:, j]) for j in range(5)]))}}
    out['baselines'] = {'definition': base['definition'], 'n_external_users': base['n_external_users'],
        'constant_50': const_metrics(lambda g: [50.0] * 5),
        'external_mean_all': const_metrics(lambda g: [base['external_mean_all'][t] for t in TRAITS]),
        'external_mean_by_gender': const_metrics(lambda g: [base['external_mean_by_gender'][refs[g]['gender']][t] for t in TRAITS])}
    for k in ('constant_50', 'external_mean_all', 'external_mean_by_gender'):
        out['baselines'][k]['skill_macro_mae'] = 1 - out['all_groups']['macro']['mae'] / out['baselines'][k]['macro']['mae']
        out['baselines'][k]['skill_macro_rmse'] = 1 - out['all_groups']['macro']['rmse'] / out['baselines'][k]['macro']['rmse']
    out['baselines']['skill_note'] = 'skill = 1 - model_error / baseline_error (positive = better than the constant)'
    # gender comparison of the PREDICTIONS (descriptive; true group means differ by gender only through sampling and the data)
    if {'m', 'f'} <= set(gen):
        out['gender_gap'] = {t: {'true_mean_diff_m_minus_f': float(Y[gen == 'm', j].mean() - Y[gen == 'f', j].mean()),
                                 'pred_mean_diff_m_minus_f': float(Pm[gen == 'm', j].mean() - Pm[gen == 'f', j].mean())} for j, t in enumerate(TRAITS)}
    p = a.out or os.path.join(run, f'evaluation_{os.path.splitext(os.path.basename(a.predictions))[0]}.json')
    json.dump(out, open(p, 'w'), indent=1)
    print(f'evaluated {len(ids)}/{len(refs)} groups; macro (all): ' + ', '.join(f'{k}={v:.3f}' for k, v in out['all_groups']['macro'].items() if 'ci' not in k) + f'\nwritten: {p}')
    if missing or bad: print(f'WARNING: {len(missing)} groups without a valid prediction; {len(bad)} invalid rows')


if __name__ == '__main__':
    main()
