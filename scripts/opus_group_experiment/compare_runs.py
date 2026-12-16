#!/usr/bin/env python3
"""Paired comparison of two (or more) prediction sets over the SAME groups. numpy only; no AUC.
  python3 compare_runs.py --base-run main_v1 --base-preds A.jsonl --new-run wc1000 --new-preds B.jsonl [--out result.json]
  python3 compare_runs.py ... --collapse-children   # new run has smaller groups nested in the base groups (e.g. 5 inside 10):
                                                    # child predictions are averaged to one prediction per base group
  python3 compare_runs.py --base-run main_v1 --base-preds A.jsonl --repeats B.jsonl C.jsonl D.jsonl   # variation across repeated samples

Groups are the unit of analysis. Differences are computed on the same groups and bootstrapped by resampling groups (within gender)
with the SAME indices for both runs, so the CI of a difference respects the pairing. Overlapping or nested groups of different sizes
are never treated as independent observations: they are collapsed onto the base groups first."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json
from evaluate_groups import pearson, spearman, mae, rmse
abs_bias = lambda y, p: float(abs(np.mean(np.asarray(p) - np.asarray(y))))   # |mean(pred - ref)|: size of systematic bias
sd_ratio = lambda y, p: float(np.std(p, ddof=1) / np.std(y, ddof=1))        # 1 = no compression; small = predictions compressed

ap = argparse.ArgumentParser()
ap.add_argument('--base-run', required=True); ap.add_argument('--base-preds', required=True)
ap.add_argument('--new-run'); ap.add_argument('--new-preds'); ap.add_argument('--repeats', nargs='*', default=[])
ap.add_argument('--run-root'); ap.add_argument('--collapse-children', action='store_true'); ap.add_argument('--out'); ap.add_argument('--boot-reps', type=int, default=2000); ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
cfg = load_config(); runs = a.run_root or os.path.join(abspath(cfg['paths']['work_dir']), 'runs')
refs = {r['group_id']: r for r in load_json(os.path.join(runs, a.base_run, 'group_reference_scores.json'))}

def read(path):
    d = {}
    for l in open(path, encoding='utf-8'):
        if not l.strip(): continue
        r = json.loads(l); ps = r.get('pred_scores')
        if isinstance(ps, dict) and all(t in ps for t in TRAITS): d[r['username']] = [float(ps[t]) for t in TRAITS]
    return d

def collapse(pred_small, small_run):
    """predictions of groups nested in base groups -> one prediction per base group (equal-weight mean of the children)"""
    base = {frozenset(m['username'] for m in g['members']): g['group_id'] for g in (json.loads(l) for l in open(os.path.join(runs, a.base_run, 'groups_private.jsonl'), encoding='utf-8'))}
    kids = {}
    for g in (json.loads(l) for l in open(os.path.join(runs, small_run, 'groups_private.jsonl'), encoding='utf-8')):
        ms = frozenset(m['username'] for m in g['members'])
        parent = [bid for b, bid in base.items() if ms <= b]
        if len(parent) != 1: sys.exit('child group is not nested in exactly one base group')
        if g['group_id'] in pred_small: kids.setdefault(parent[0], []).append(pred_small[g['group_id']])
    need = len(next(iter(base))) // len(ms)
    return {b: list(np.mean(v, axis=0)) for b, v in kids.items() if len(v) == need}

B = read(a.base_preds); out = {'base': {'run': a.base_run, 'predictions': os.path.basename(a.base_preds)}}
ids = sorted(g for g in refs if g in B)
if a.new_preds:
    N = read(a.new_preds)
    if a.collapse_children: N = collapse(N, a.new_run)
    ids = sorted(g for g in ids if g in N)
    out['new'] = {'run': a.new_run, 'predictions': os.path.basename(a.new_preds), 'collapsed_children_to_base_groups': a.collapse_children}
    Y = np.array([[refs[g][t] for t in TRAITS] for g in ids]); PB = np.array([B[g] for g in ids]); PN = np.array([N[g] for g in ids]); gen = np.array([refs[g]['gender'] for g in ids])
    out['n_paired_groups'] = len(ids); out['n_base_groups'] = len(refs)
    strata = [np.where(gen == g)[0] for g in sorted(set(gen))]
    def stat(idx, j=None):
        f = {}
        for k, fn in (('pearson', pearson), ('spearman', spearman), ('mae', mae), ('rmse', rmse), ('abs_bias', abs_bias), ('sd_ratio', sd_ratio)):
            cols = range(5) if j is None else [j]
            f[k] = float(np.nanmean([fn(Y[idx, c], PN[idx, c]) - fn(Y[idx, c], PB[idx, c]) for c in cols]))
        return f
    full = np.arange(len(ids)); res = {}
    rng = np.random.default_rng(a.seed); boots = [np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(a.boot_reps)]
    for name, j in [(t, k) for k, t in enumerate(TRAITS)] + [('macro', None)]:
        d = stat(full, j); bs = {k: [] for k in d}
        for idx in boots:
            for k, v in stat(idx, j).items():
                if np.isfinite(v): bs[k].append(v)
        res[name] = {f'delta_{k}': {'value': v, 'ci95_paired_bootstrap': [float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))] if len(bs[k]) > 100 else None} for k, v in d.items()}
        c = [0, 1, 2, 3, 4] if j is None else [j]
        res[name]['mean_abs_change_in_prediction'] = float(np.mean(np.abs(PN[:, c] - PB[:, c])))
        res[name]['correlation_between_the_two_prediction_sets'] = float(np.nanmean([pearson(PB[:, k], PN[:, k]) for k in c]))
        res[name]['bias_pred_minus_ref_base_and_new'] = {'base': [float(np.mean(PB[:, k] - Y[:, k])) for k in c], 'new': [float(np.mean(PN[:, k] - Y[:, k])) for k in c], 'traits': [TRAITS[k] for k in c]}
        res[name]['sd_ratio_base_and_new'] = {'base': [sd_ratio(Y[:, k], PB[:, k]) for k in c], 'new': [sd_ratio(Y[:, k], PN[:, k]) for k in c]}
        res[name]['mean_signed_change_in_prediction'] = float(np.mean(PN[:, c] - PB[:, c]))
    out['paired_differences_new_minus_base'] = res
    out['gender'] = {g: {'n': int((gen == g).sum()), 'delta_macro': stat(np.where(gen == g)[0])} for g in sorted(set(gen))}
    out['note'] = 'Positive delta_pearson / negative delta_mae / negative delta_abs_bias = the new setting is better; positive delta_sd_ratio = less compression. Differences within one group set are paired; small samples give wide intervals.'
if a.repeats:
    reps = [read(p) for p in a.repeats]; allr = [B] + reps
    ids2 = sorted(g for g in refs if all(g in r for r in allr))
    arr = np.array([[r[g] for g in ids2] for r in allr])        # (runs, groups, traits)
    Y2 = np.array([[refs[g][t] for t in TRAITS] for g in ids2])
    out['repeats'] = {'n_prediction_sets': len(allr), 'n_groups': len(ids2),
                      'mean_sd_of_prediction_across_sets_per_trait': {t: float(arr[:, :, j].std(axis=0, ddof=1).mean()) for j, t in enumerate(TRAITS)},
                      'macro_pearson_per_set': [float(np.nanmean([pearson(Y2[:, j], r[:, j]) for j in range(5)])) for r in arr],
                      'macro_mae_per_set': [float(np.mean([mae(Y2[:, j], r[:, j]) for j in range(5)])) for r in arr],
                      'note': 'Use identical inputs sent repeatedly (runner --tag) to isolate model randomness, and different --sampling-seed runs to isolate text-sampling variation; the difference between the two spreads is the contribution of the text sample.'}
tag = lambda path: os.path.basename(os.path.dirname(path)) or 'x'
p = a.out or os.path.join(runs, a.base_run, 'comparisons', f"{tag(a.base_preds)}__vs__{a.new_run or 'repeats'}_{tag(a.new_preds) if a.new_preds else 'repeats'}.json")
os.makedirs(os.path.dirname(p), exist_ok=True)
if os.path.exists(p): sys.exit(f'refusing to overwrite existing comparison file {p}: pass --out with a new name')
json.dump(out, open(p, 'w'), indent=1); print('written', p)
