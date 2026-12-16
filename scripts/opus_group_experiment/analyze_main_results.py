#!/usr/bin/env python3
"""Reproducible analysis of one COMPLETED run (reads predictions, never modifies them). numpy + matplotlib, no LLM, no AUC.
  python3 analyze_main_results.py --run-name main_v1 [--exclude-groups grp10_001,grp10_020]
Writes <run>/analysis/{analysis_results.json, tables.md, *.png}. Private membership/usernames are never read or printed."""
import argparse, json, os, sys, glob
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json
from evaluate_groups import pearson, spearman, mae, rmse, fisher_ci, metrics

ap = argparse.ArgumentParser(); ap.add_argument('--run-name', default='main_v1'); ap.add_argument('--tag', default='main_opus')
ap.add_argument('--exclude-groups', default='grp10_001,grp10_020'); ap.add_argument('--boot-reps', type=int, default=2000); ap.add_argument('--perm-reps', type=int, default=10000); ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args(); cfg = load_config(); run = os.path.join(abspath(cfg['paths']['work_dir']), 'runs', a.run_name)
out = os.path.join(run, 'analysis'); os.makedirs(out, exist_ok=True)
refs = load_json(os.path.join(run, 'group_reference_scores.json')); base = load_json(os.path.join(run, 'baseline_constants.json'))
pf = os.path.join(run, 'predictions', a.tag, 'predictions.jsonl'); st = load_json(os.path.join(run, 'predictions', a.tag, 'run_status.json'))
recs = [json.loads(l) for l in open(pf, encoding='utf-8') if l.strip()]
exp = [r['group_id'] for r in refs]; ids = [r['username'] for r in recs]
V = {'n_predictions': len(recs), 'unique_ids': len(set(ids)), 'ids_match_expected_groups': set(ids) == set(exp), 'all_five_scores': all(all(t in r['pred_scores'] for t in TRAITS) for r in recs),
     'all_in_0_100': all(0 <= r['pred_scores'][t] <= 100 for r in recs for t in TRAITS), 'models_recorded': sorted({r['model'] for r in recs}), 'status': st['status'],
     'inputs_or_scores_leak_in_records': any(r['true_scores'] or r['buckets'] for r in recs), 'integer_valued_predictions': all(float(r['pred_scores'][t]).is_integer() for r in recs for t in TRAITS)}
byid = {r['username']: r for r in recs}; order = sorted(exp)
Y = np.array([[next(x for x in refs if x['group_id'] == g)[t] for t in TRAITS] for g in order]); P = np.array([[byid[g]['pred_scores'][t] for t in TRAITS] for g in order])
gen = np.array([next(x for x in refs if x['group_id'] == g)['gender'] for g in order]); gid = np.array(order)
excl = set(a.exclude_groups.split(',')) if a.exclude_groups else set()
BASES = {'constant_50': lambda g, gn: np.full(5, 50.0), 'external_mean_all': lambda g, gn: np.array([base['external_mean_all'][t] for t in TRAITS]),
         'external_mean_by_gender': lambda g, gn: np.array([base['external_mean_by_gender'][gn][t] for t in TRAITS])}
BM = {k: np.array([f(g, gn) for g, gn in zip(gid, gen)]) for k, f in BASES.items()}
rng0 = np.random.default_rng(a.seed)

def strata(mask): return [np.where(gen[mask] == g)[0] for g in sorted(set(gen[mask]))]
def analyse(mask, label):
    y, p = Y[mask], P[mask]; n = len(y); res = {'n_groups': int(n), 'metrics': metrics(y, p, strata(mask), a.boot_reps, a.seed)}
    # baselines + paired bootstrap of the MAE / RMSE difference (model minus baseline; negative = model better)
    sts = strata(mask); rng = np.random.default_rng(a.seed + 7); boots = [np.concatenate([rng.choice(s, len(s)) for s in sts]) for _ in range(a.boot_reps)]
    res['baselines'] = {}
    for k, B in BM.items():
        b = B[mask]; d = {}
        for j, t in enumerate(TRAITS + ['macro']):
            cols = [j] if j < 5 else range(5)
            f = lambda idx, fn: float(np.mean([fn(y[idx, c], p[idx, c]) - fn(y[idx, c], b[idx, c]) for c in cols])); full = np.arange(n)
            e = {'baseline_mae': float(np.mean([mae(y[:, c], b[:, c]) for c in cols])), 'baseline_rmse': float(np.mean([rmse(y[:, c], b[:, c]) for c in cols])),
                 'model_mae': float(np.mean([mae(y[:, c], p[:, c]) for c in cols])), 'model_rmse': float(np.mean([rmse(y[:, c], p[:, c]) for c in cols])),
                 'delta_mae': f(full, mae), 'delta_rmse': f(full, rmse)}
            for nm, fn in (('delta_mae', mae), ('delta_rmse', rmse)):
                bs = [f(i, fn) for i in boots]; e[nm + '_ci95_paired_bootstrap'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            d[t] = e
        res['baselines'][k] = d
    # distribution / compression / bias
    dist = {}
    for j, t in enumerate(TRAITS):
        yy, pp = y[:, j], p[:, j]; slope = float(np.cov(pp, yy)[0, 1] / yy.var(ddof=1)) if n > 2 else None
        bias = float(pp.mean() - yy.mean()); bs = [float(np.mean(pp[i] - yy[i])) for i in boots]
        dist[t] = {'ref_mean': float(yy.mean()), 'ref_sd': float(yy.std(ddof=1)), 'ref_min': float(yy.min()), 'ref_max': float(yy.max()),
                   'pred_mean': float(pp.mean()), 'pred_sd': float(pp.std(ddof=1)), 'pred_min': float(pp.min()), 'pred_max': float(pp.max()), 'pred_unique_values': int(len(set(pp))),
                   'sd_ratio_pred_over_ref': float(pp.std(ddof=1) / yy.std(ddof=1)), 'range_ratio': float((pp.max() - pp.min()) / (yy.max() - yy.min())),
                   'bias_pred_minus_ref': bias, 'bias_ci95_paired_bootstrap': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   'slope_of_pred_on_ref': slope, 'share_pred_within_40_60': float(np.mean((pp >= 40) & (pp <= 60))), 'share_ref_within_40_60': float(np.mean((yy >= 40) & (yy <= 60))),
                   'mae_over_ref_sd': float(mae(yy, pp) / yy.std(ddof=1)), 'rmse_over_ref_sd': float(rmse(yy, pp) / yy.std(ddof=1)),
                   'spearman_abs_error_vs_distance_of_ref_from_ref_mean': spearman(np.abs(pp - yy), np.abs(yy - yy.mean())), 'pearson_signed_error_vs_ref': pearson(pp - yy, yy)}
    res['distribution'] = dist
    return res

masks = {'all_40': np.ones(len(order), bool), 'gender_m': gen == 'm', 'gender_f': gen == 'f', 'excluding_text_budget_exception_groups': ~np.isin(gid, list(excl))}
R = {l: analyse(m, l) for l, m in masks.items()}
# ---- permutation evidence (exact p-values are NOT claimed; Monte-Carlo, 10,000 permutations)
def perm(y, p, groups=None, reps=a.perm_reps):
    rng = np.random.default_rng(a.seed + 99); obs = np.array([pearson(y[:, j], p[:, j]) for j in range(5)]); mo = np.nanmean(obs); cnt = np.zeros(5); cm = 0
    for _ in range(reps):
        if groups is None: pi = rng.permutation(len(y))
        else:
            pi = np.arange(len(y))
            for g in sorted(set(groups)): ix = np.where(groups == g)[0]; pi[ix] = rng.permutation(ix)
        q = p[pi]; r = np.array([pearson(y[:, j], q[:, j]) for j in range(5)]); cnt += (r >= obs); cm += (np.nanmean(r) >= mo)
    pv = (cnt + 1) / (reps + 1); order_ = np.argsort(pv); holm = np.empty(5); run_max = 0
    for rank, k in enumerate(order_): run_max = max(run_max, min(1, (5 - rank) * pv[k])); holm[k] = run_max
    return {'pearson_obs': {t: float(o) for t, o in zip(TRAITS, obs)}, 'p_one_sided_per_trait': {t: float(x) for t, x in zip(TRAITS, pv)}, 'p_holm_adjusted_over_5_traits': {t: float(x) for t, x in zip(TRAITS, holm)},
            'macro_pearson_obs': float(mo), 'macro_p_one_sided': float((cm + 1) / (reps + 1))}
R['permutation_all_groups'] = perm(Y, P)
# within-gender: remove gender-level mean differences, permute inside gender
Yw, Pw = Y.copy(), P.copy()
for g in sorted(set(gen)): Yw[gen == g] -= Y[gen == g].mean(0); Pw[gen == g] -= P[gen == g].mean(0)
pw = perm(Yw, Pw, groups=gen); pw['description'] = 'association after subtracting each gender\'s mean from predictions and references; permuted within gender'
pw['pearson_within_gender_ci95_fisher_approx_df_n_minus_2'] = {t: fisher_ci(pw['pearson_obs'][t], len(Y) - 1) for t in TRAITS}; R['permutation_within_gender'] = pw
# gender difference descriptive
R['gender_difference_descriptive'] = {t: {'ref_m_minus_f': float(Y[gen == 'm', j].mean() - Y[gen == 'f', j].mean()), 'pred_m_minus_f': float(P[gen == 'm', j].mean() - P[gen == 'f', j].mean())} for j, t in enumerate(TRAITS)}
# model metadata
tin = [r['tokens_in'] for r in recs]; R['run_metadata'] = {'status': st, 'tokens_in_mean': float(np.mean(tin)), 'tokens_out_mean': float(np.mean([r['tokens_out'] for r in recs])), 'cost_usd_reported_total': float(sum(r['cost_usd_reported'] or 0 for r in recs)),
    'model_field_values_in_predictions': V['models_recorded'], 'keys_saved_per_prediction': sorted(recs[0]),
    'exact_model_id_verifiable_from_saved_files': False, 'why': 'the runner saves only the alias passed to --model and token/cost counters; the CLI JSON field that names the served model (modelUsage) was not saved.'}
R['validation'] = V; R['excluded_groups'] = sorted(excl)
json.dump(R, open(os.path.join(out, 'analysis_results.json'), 'w'), indent=1)

# ---------------------------------------------------------------- tables
f2 = lambda x: f'{x:.2f}'; f1 = lambda x: f'{x:.1f}'; ci = lambda c: f'[{c[0]:.2f}, {c[1]:.2f}]'
L = []
for lab in masks:
    r = R[lab]; L.append(f'\n### {lab} (n={r["n_groups"]})\n\n| trait | Pearson [95% bootstrap CI] | Spearman | MAE | RMSE | MAE const-50 | MAE ext.mean | RMSE const-50 | RMSE ext.mean |\n|---|---|---|---|---|---|---|---|---|')
    for t in TRAITS + ['macro']:
        m = r['metrics']['per_trait'][t] if t != 'macro' else r['metrics']['macro']
        b1, b2 = r['baselines']['constant_50'][t], r['baselines']['external_mean_all'][t]
        pe = f'{m["pearson"]:.2f} {ci(m["pearson_ci95_bootstrap"])}' if t != 'macro' else f'{m["pearson"]:.2f} {ci(m["pearson_ci95_bootstrap"])}'
        L.append(f'| {t} | {pe} | {f2(m["spearman"])} | {f1(m["mae"])} | {f1(m["rmse"])} | {f1(b1["baseline_mae"])} | {f1(b2["baseline_mae"])} | {f1(b1["baseline_rmse"])} | {f1(b2["baseline_rmse"])} |')
L.append('\n### distribution (all 40)\n\n| trait | ref mean (SD) [min-max] | pred mean (SD) [min-max] | SD ratio | bias [CI] | slope pred~ref | share pred in 40-60 |\n|---|---|---|---|---|---|---|')
for t, d in R['all_40']['distribution'].items():
    L.append(f'| {t} | {f1(d["ref_mean"])} ({f1(d["ref_sd"])}) [{f1(d["ref_min"])}-{f1(d["ref_max"])}] | {f1(d["pred_mean"])} ({f1(d["pred_sd"])}) [{d["pred_min"]:.0f}-{d["pred_max"]:.0f}] | {f2(d["sd_ratio_pred_over_ref"])} | {f1(d["bias_pred_minus_ref"])} {ci([x for x in d["bias_ci95_paired_bootstrap"]])} | {f2(d["slope_of_pred_on_ref"])} | {d["share_pred_within_40_60"]:.2f} |')
L.append('\n### permutation evidence (one-sided, Monte-Carlo, Holm over 5 traits)\n')
for k in ('permutation_all_groups', 'permutation_within_gender'):
    q = R[k]; L.append(f'{k}: macro r={q["macro_pearson_obs"]:.2f}, p={q["macro_p_one_sided"]:.4f}; per trait r/p/p_holm: ' + '; '.join(f'{t} {q["pearson_obs"][t]:.2f}/{q["p_one_sided_per_trait"][t]:.4f}/{q["p_holm_adjusted_over_5_traits"][t]:.4f}' for t in TRAITS))
open(os.path.join(out, 'tables.md'), 'w').write('\n'.join(L) + '\n')

# ---------------------------------------------------------------- plots (static PNG; palette slots 1-3 of the reference palette, validated)
C = {'m': '#257de0', 'f': '#f47230', 'third': '#00b894', 'text': '#191919', 'sub': '#666666', 'grid': '#e6e6e6'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': C['text'], 'xtick.color': C['sub'], 'ytick.color': C['sub'], 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})
NAMES = [t.capitalize() for t in TRAITS]
fig, ax = plt.subplots(2, 3, figsize=(13, 8)); ax = ax.ravel()
for j, t in enumerate(TRAITS):
    for g, lab in (('m', 'male groups'), ('f', 'female groups')):
        mk = gen == g; ax[j].scatter(Y[mk, j], P[mk, j], s=34, color=C[g], edgecolor='white', linewidth=1.2, label=lab, zorder=3)
    lo, hi = 10, 90; ax[j].plot([lo, hi], [lo, hi], color='#999999', ls='--', lw=1); sl, ic = np.polyfit(Y[:, j], P[:, j], 1); xs = np.array([Y[:, j].min(), Y[:, j].max()]); ax[j].plot(xs, sl * xs + ic, color=C['text'], lw=1.5)
    d = R['all_40']['metrics']['per_trait'][t]; ax[j].set_title(f'{NAMES[j]}: r={d["pearson"]:.2f}, MAE={d["mae"]:.1f}', loc='left', fontsize=10, color=C['text'])
    ax[j].set_xlim(lo, hi); ax[j].set_ylim(lo, hi); ax[j].set_xlabel('group reference score (mean self-report of 10 users)'); ax[j].set_ylabel('Opus prediction'); ax[j].grid(color=C['grid'], lw=0.6); ax[j].set_axisbelow(True)
ax[5].axis('off'); h, l = ax[0].get_legend_handles_labels(); ax[5].legend(h, l, loc='upper left', frameon=False)
ax[5].text(0, 0.55, 'dashed gray = perfect agreement (y = x)\nblack line = least-squares fit of prediction on reference\n40 groups of 10 users; each dot is one group', color=C['sub'], transform=ax[5].transAxes, va='top')
fig.tight_layout(); fig.savefig(os.path.join(out, 'scatter_pred_vs_ref.png'), dpi=160); plt.close(fig)

fig, ax = plt.subplots(1, 5, figsize=(14, 4.6), sharey=True)
for j, t in enumerate(TRAITS):
    for k, (vals, col, nm) in enumerate(((Y[:, j], C['m'], 'reference'), (P[:, j], C['f'], 'Opus'))):
        ax[j].boxplot(vals, positions=[k], widths=0.5, showfliers=False, medianprops={'color': C['text']}, boxprops={'color': col}, whiskerprops={'color': col}, capprops={'color': col})
        ax[j].scatter(np.full(len(vals), k) + np.random.default_rng(1).uniform(-.15, .15, len(vals)), vals, s=14, color=col, alpha=.75, edgecolor='white', linewidth=.6, zorder=3)
    ax[j].set_xticks([0, 1]); ax[j].set_xticklabels(['reference', 'Opus']); ax[j].set_title(NAMES[j], fontsize=10, loc='left'); ax[j].axhline(50, color='#999999', ls=':', lw=1); ax[j].grid(axis='y', color=C['grid'], lw=.6); ax[j].set_axisbelow(True)
ax[0].set_ylabel('score (0-100); dotted line = 50'); fig.suptitle('Distribution of group reference scores vs Opus predictions (40 groups)', x=0.01, ha='left', fontsize=11); fig.tight_layout(); fig.savefig(os.path.join(out, 'distributions.png'), dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4.8)); w = 0.26; x = np.arange(6); labs = NAMES + ['Macro']
for k, (nm, col, getter) in enumerate((('Opus', C['m'], 'model_mae'), ('constant 50', C['f'], None), ('external mean', C['third'], None))):
    vals = [R['all_40']['baselines']['constant_50'][t]['model_mae'] if k == 0 else R['all_40']['baselines']['constant_50' if k == 1 else 'external_mean_all'][t]['baseline_mae'] for t in TRAITS + ['macro']]
    ax.bar(x + (k - 1) * w, vals, w - 0.03, color=col, label=nm)
ax.set_ylim(0, 15.5); ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel('MAE (score points, 40 groups)'); ax.grid(axis='y', color=C['grid'], lw=.6); ax.set_axisbelow(True); ax.legend(frameon=False, ncol=3, loc='upper left'); ax.set_title('Mean absolute error: Opus vs baselines that use no evaluation targets', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(out, 'mae_vs_baselines.png'), dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 4.8)); ypos = np.arange(5)[::-1]
for k, (lab, col, dy) in enumerate((('all 40', C['text'], 0.25), ('male groups (20)', C['m'], 0), ('female groups (20)', C['f'], -0.25))):
    key = ['all_40', 'gender_m', 'gender_f'][k]
    for j, t in enumerate(TRAITS):
        m = R[key]['metrics']['per_trait'][t]; lo, hi = m['pearson_ci95_bootstrap']
        ax.plot([lo, hi], [ypos[j] + dy] * 2, color=col, lw=1.6); ax.scatter([m['pearson']], [ypos[j] + dy], s=34, color=col, edgecolor='white', zorder=3, label=lab if j == 0 else None)
ax.axvline(0, color='#999999', lw=1); ax.set_yticks(ypos); ax.set_yticklabels(NAMES); ax.set_xlabel('Pearson r with 95% bootstrap interval (groups resampled within gender)'); ax.grid(axis='x', color=C['grid'], lw=.6); ax.legend(frameon=False, loc='lower right'); ax.set_title('Correlation between prediction and group reference', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(out, 'pearson_with_ci.png'), dpi=160); plt.close(fig)

fig, ax = plt.subplots(1, 5, figsize=(14, 3.9), sharey=True)
for j, t in enumerate(TRAITS):
    for g in ('m', 'f'): mk = gen == g; ax[j].scatter(Y[mk, j], P[mk, j] - Y[mk, j], s=24, color=C[g], edgecolor='white', linewidth=.8, zorder=3)
    ax[j].axhline(0, color='#999999', lw=1); sl, ic = np.polyfit(Y[:, j], P[:, j] - Y[:, j], 1); xs = np.array([Y[:, j].min(), Y[:, j].max()]); ax[j].plot(xs, sl * xs + ic, color=C['text'], lw=1.4)
    ax[j].set_title(NAMES[j], fontsize=10, loc='left'); ax[j].set_xlabel('reference score'); ax[j].grid(color=C['grid'], lw=.6); ax[j].set_axisbelow(True)
ax[0].set_ylabel('error = prediction - reference'); fig.suptitle('Signed error vs reference score (a downward slope = predictions compressed toward the middle)', x=0.01, ha='left', fontsize=11); fig.tight_layout(); fig.savefig(os.path.join(out, 'error_vs_reference.png'), dpi=160); plt.close(fig)
print('written', out); print(open(os.path.join(out, 'tables.md')).read())
