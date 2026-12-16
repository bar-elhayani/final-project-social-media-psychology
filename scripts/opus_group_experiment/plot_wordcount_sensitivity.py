#!/usr/bin/env python3
"""Performance against words per user for the SAME 40 groups (main_v1=100, wc250, wc500, wc1000). Reads predictions only; no model calls.
  python3 plot_wordcount_sensitivity.py [--rerun-tag rerun_opus] [--allow-partial]
Panels: macro Pearson, macro MAE, mean SD-ratio (1 = no compression), mean |bias|. Intervals: bootstrap over groups within gender, SAME resampled
groups for every budget (paired design). The repeat of main_v1 (if present) is drawn as a second point at 100 words to show model-run noise.
Writes <runs>/main_v1/comparisons/wordcount_sensitivity.{json,png}. Refuses to overwrite."""
import argparse, json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json
from evaluate_groups import pearson, mae
ap = argparse.ArgumentParser(); ap.add_argument('--run-root'); ap.add_argument('--rerun-tag', default='rerun_opus'); ap.add_argument('--allow-partial', action='store_true')
ap.add_argument('--boot-reps', type=int, default=2000); ap.add_argument('--seed', type=int, default=42); a = ap.parse_args()
runs = a.run_root or os.path.join(abspath(load_config()['paths']['work_dir']), 'runs'); out = os.path.join(runs, 'main_v1', 'comparisons'); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, 'wordcount_sensitivity.json')): sys.exit('wordcount_sensitivity.json exists: refusing to overwrite')
refs = {r['group_id']: r for r in load_json(os.path.join(runs, 'main_v1', 'group_reference_scores.json'))}; ids = sorted(refs)
Y = np.array([[refs[g][t] for t in TRAITS] for g in ids]); gen = np.array([refs[g]['gender'] for g in ids]); strata = [np.where(gen == g)[0] for g in sorted(set(gen))]
base = load_json(os.path.join(runs, 'main_v1', 'baseline_constants.json')); ext = np.array([[base['external_mean_all'][t] for t in TRAITS]] * len(ids))
def load(p):
    d = {}
    for l in open(p, encoding='utf-8'):
        if l.strip(): r = json.loads(l); d[r['username']] = [float(r['pred_scores'][t]) for t in TRAITS]
    return d
sets = []   # (label, words_per_user, preds path)
for run, tag, lab in (('main_v1', 'main_opus', 'main_v1'), ('wc250', 'main_opus', 'wc250'), ('wc500', 'main_opus', 'wc500'), ('wc1000', 'main_opus', 'wc1000'), ('main_v1', a.rerun_tag, 'main_v1 repeat')):
    p = os.path.join(runs, run, 'predictions', tag, 'predictions.jsonl')
    if not os.path.exists(p): continue
    d = load(p)
    if len(d) < len(ids) and not a.allow_partial: sys.exit(f'{lab}: only {len(d)}/{len(ids)} predictions (use --allow-partial to ignore incomplete sets)')
    if len(d) < len(ids): continue
    wpu = np.mean([m['words'] for g in (json.loads(l) for l in open(os.path.join(runs, run, 'groups_private.jsonl'), encoding='utf-8')) for m in g['members']])
    sets.append((lab, float(wpu), np.array([d[g] for g in ids])))
if len(sets) < 2: sys.exit('fewer than two complete prediction sets: nothing to compare yet')
def stats(idx, P):
    y, p = Y[idx], P[idx]
    return {'macro_pearson': float(np.nanmean([pearson(y[:, j], p[:, j]) for j in range(5)])), 'macro_mae': float(np.mean(np.abs(y - p))),
            'mean_sd_ratio': float(np.mean(p.std(0, ddof=1) / y.std(0, ddof=1))), 'mean_abs_bias': float(np.mean(np.abs((p - y).mean(0))))}
rng = np.random.default_rng(a.seed); boots = [np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(a.boot_reps)]
full = np.arange(len(ids)); R = {}
for lab, w, P in sets:
    pt = stats(full, P); bs = [stats(i, P) for i in boots]
    R[lab] = {'words_per_user_mean': w, **{k: {'value': v, 'ci95': [float(np.nanpercentile([b[k] for b in bs], 2.5)), float(np.nanpercentile([b[k] for b in bs], 97.5))]} for k, v in pt.items()}}
R['baselines_macro_mae'] = {'constant_50': float(np.mean(np.abs(Y - 50))), 'external_mean_all': float(np.mean(np.abs(Y - ext)))}
json.dump(R, open(os.path.join(out, 'wordcount_sensitivity.json'), 'w'), indent=1)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), facecolor='white'); titles = {'macro_pearson': 'Macro Pearson', 'macro_mae': 'Macro MAE (points)', 'mean_sd_ratio': 'SD ratio (pred/ref; 1 = no compression)', 'mean_abs_bias': 'Mean |bias| (points)'}
for k, (m, t) in enumerate(titles.items()):
    for lab, w, P in sets:
        v = R[lab][m]; main = lab != 'main_v1 repeat'; x = w * (1.0 if main else 1.04)
        ax[k].errorbar(x, v['value'], yerr=[[v['value'] - v['ci95'][0]], [v['ci95'][1] - v['value']]], fmt='o' if main else 's', color='#257de0' if main else '#f47230', capsize=3, ms=6, lw=1.4)
    xs = [w for lab, w, _ in sets if lab != 'main_v1 repeat']; ys = [R[lab][m]['value'] for lab, w, _ in sets if lab != 'main_v1 repeat']; ax[k].plot(xs, ys, color='#257de0', lw=1.2, alpha=.6)
    if m == 'macro_mae':
        for nm, c in (('constant_50', '#999999'), ('external_mean_all', '#00b894')): ax[k].axhline(R['baselines_macro_mae'][nm], color=c, ls='--', lw=1.2, label=nm)
        ax[k].legend(frameon=False, fontsize=8)
    if m == 'macro_pearson': ax[k].axhline(0, color='#999999', lw=1)
    if m == 'mean_sd_ratio': ax[k].axhline(1, color='#999999', lw=1)
    ax[k].set_xscale('log'); ax[k].set_xlabel('mean words per user'); ax[k].set_title(t, fontsize=10); ax[k].grid(color='#e6e6e6', lw=.6)
fig.text(0.01, 0.01, 'blue = word-budget runs (same 40 groups); orange square = exact repeat of main_v1 (model-run noise). Bars: 95% paired bootstrap over groups.', fontsize=8)
plt.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(os.path.join(out, 'wordcount_sensitivity.png'), dpi=150); print('written', out)
