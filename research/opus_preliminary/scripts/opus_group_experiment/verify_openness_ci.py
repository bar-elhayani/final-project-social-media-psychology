#!/usr/bin/env python3
"""Diagnostic (read-only on predictions): why does the Openness bootstrap CI include 0 while the permutation test is 'significant'?
Does not change analysis_results.json; writes analysis/statistical_verification.json. numpy only. No model calls."""
import json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json
from evaluate_groups import pearson, fisher_ci
cfg = load_config(); run = os.path.join(abspath(cfg['paths']['work_dir']), 'runs', 'main_v1'); out = os.path.join(run, 'analysis')
refs = load_json(os.path.join(run, 'group_reference_scores.json'))
recs = {json.loads(l)['username']: json.loads(l) for l in open(os.path.join(run, 'predictions', 'main_opus', 'predictions.jsonl'), encoding='utf-8') if l.strip()}
order = sorted(r['group_id'] for r in refs); R = {r['group_id']: r for r in refs}
gen = np.array([R[g]['gender'] for g in order]); n = len(order)
def erf_cdf(z): return 0.5 * (1 + math.erf(z / math.sqrt(2)))
def t_p_two_sided(r, n):  # t distribution tail by numeric integration (no scipy needed)
    t = abs(r) * math.sqrt((n - 2) / (1 - r * r)); df = n - 2
    xs = np.linspace(t, 60, 400001); c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    f = c * (1 + xs ** 2 / df) ** (-(df + 1) / 2); return float(2 * np.trapz(f, xs))
res = {}
for t in TRAITS:
    y = np.array([R[g][t] for g in order], float); p = np.array([recs[g]['pred_scores'][t] for g in order], float)
    r = pearson(y, p); rng = np.random.default_rng(1)
    # bootstrap: (a) stratified by gender (what the report used), (b) plain over groups
    strata = [np.where(gen == g)[0] for g in sorted(set(gen))]
    bs_s = np.array([pearson(y[i], p[i]) for i in (np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(20000))])
    bs_p = np.array([pearson(y[i], p[i]) for i in (rng.choice(n, n) for _ in range(20000))])
    bs_s = bs_s[np.isfinite(bs_s)]; bs_p = bs_p[np.isfinite(bs_p)]
    # BCa-like bias correction (median bias only) for stratified
    z0 = float(np.sqrt(2) * 0)  # placeholder replaced below
    from statistics import NormalDist
    nd = NormalDist(); z0 = nd.inv_cdf(min(max(np.mean(bs_s < r), 1e-6), 1 - 1e-6))
    # jackknife acceleration
    jk = np.array([pearson(np.delete(y, i), np.delete(p, i)) for i in range(n)]); d = jk.mean() - jk
    acc = float((d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5)) if (d ** 2).sum() > 0 else 0.0
    def bca(alpha):
        za = nd.inv_cdf(alpha); a1 = nd.cdf(z0 + (z0 + za) / (1 - acc * (z0 + za))); return float(np.quantile(bs_s, a1))
    # permutation, two-sided and one-sided, 100k perms
    rp = np.random.default_rng(2); perm = np.array([pearson(y, p[rp.permutation(n)]) for _ in range(100000)])
    res[t] = {'r': r, 'n': n, 'n_distinct_pred_values': int(len(set(p))),
        'fisher_ci95': fisher_ci(r, n),
        'bootstrap_stratified_pct95': [float(np.percentile(bs_s, 2.5)), float(np.percentile(bs_s, 97.5))],
        'bootstrap_plain_pct95': [float(np.percentile(bs_p, 2.5)), float(np.percentile(bs_p, 97.5))],
        'bootstrap_stratified_pct90': [float(np.percentile(bs_s, 5)), float(np.percentile(bs_s, 95))],
        'bootstrap_stratified_bca95': [bca(0.025), bca(0.975)], 'bca_z0': z0, 'bca_acceleration': acc,
        'bootstrap_share_r_le_0_stratified': float(np.mean(bs_s <= 0)), 'bootstrap_skew_median_minus_r': float(np.median(bs_s) - r),
        't_test_p_two_sided': t_p_two_sided(r, n), 't_test_p_one_sided': t_p_two_sided(r, n) / 2,
        'perm_p_one_sided_100k': float((np.sum(perm >= r) + 1) / (len(perm) + 1)), 'perm_p_two_sided_100k': float((np.sum(np.abs(perm) >= abs(r)) + 1) / (len(perm) + 1)),
        'leave_one_out_r_min_max': [float(jk.min()), float(jk.max())]}
    # Holm (one- and two-sided) computed after loop
ps1 = np.array([res[t]['perm_p_one_sided_100k'] for t in TRAITS]); ps2 = np.array([res[t]['perm_p_two_sided_100k'] for t in TRAITS])
def holm(pv):
    o = np.argsort(pv); h = np.empty(5); m = 0
    for k, i in enumerate(o): m = max(m, min(1, (5 - k) * pv[i])); h[i] = m
    return h
for t, a_, b_ in zip(TRAITS, holm(ps1), holm(ps2)): res[t]['holm_one_sided'] = float(a_); res[t]['holm_two_sided'] = float(b_)
json.dump(res, open(os.path.join(out, 'statistical_verification.json'), 'w'), indent=1)
for t in TRAITS:
    x = res[t]; f = lambda v: '[%.2f, %.2f]' % tuple(v)
    print(f"{t[:5]} r={x['r']:.3f} distinct_pred={x['n_distinct_pred_values']} fisher={f(x['fisher_ci95'])} boot_strat={f(x['bootstrap_stratified_pct95'])} boot_plain={f(x['bootstrap_plain_pct95'])} boot90={f(x['bootstrap_stratified_pct90'])} bca={f(x['bootstrap_stratified_bca95'])} P(r<=0)={x['bootstrap_share_r_le_0_stratified']:.3f} t_p2={x['t_test_p_two_sided']:.4f} perm_p1={x['perm_p_one_sided_100k']:.4f} perm_p2={x['perm_p_two_sided_100k']:.4f} holm1={x['holm_one_sided']:.3f} holm2={x['holm_two_sided']:.3f} loo={f(x['leave_one_out_r_min_max'])}")
