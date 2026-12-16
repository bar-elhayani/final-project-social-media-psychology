#!/usr/bin/env python3
"""Sensitivity analysis of the five completed prediction sets on the SAME 40 groups (reads predictions only; no model calls; no AUC).
  python3 analyze_sensitivity_v1.py [--out-name sensitivity_analysis]
Runs: 100 words (main_v1/main_opus), 100 words repeat (main_v1/rerun_opus), 250 (wc250), 500 (wc500), 1000 (wc1000).
Intervals: percentile bootstrap over GROUPS, resampled within gender, with the SAME resampled groups for every run (paired).
Tests: two-sided paired swap-permutation (each group's two predictions are swapped at random), Monte-Carlo; Holm correction in stated families.
Writes <runs>/main_v1/<out-name>/ (refuses to overwrite). Never modifies predictions, groups or reference scores; hashes are verified before and after."""
import argparse, hashlib, json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config, load_json
try: from scipy.stats import rankdata as _rd
except Exception: _rd = None
ap = argparse.ArgumentParser(); ap.add_argument('--out-name', default='sensitivity_analysis'); ap.add_argument('--boot', type=int, default=4000); ap.add_argument('--perm', type=int, default=20000); ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--long-output-tokens', type=int, default=60); a = ap.parse_args()
runs_dir = os.path.join(abspath(load_config()['paths']['work_dir']), 'runs'); out = os.path.join(runs_dir, 'main_v1', a.out_name)
if os.path.exists(out): sys.exit(f'{out} exists: refusing to overwrite (use --out-name)')
os.makedirs(out)
RUNS = [('b100', 'main_v1', 'main_opus', '100'), ('b100r', 'main_v1', 'rerun_opus', '100 (חזרה)'), ('b250', 'wc250', 'main_opus', '250'), ('b500', 'wc500', 'main_opus', '500'), ('b1000', 'wc1000', 'main_opus', '1000')]
KEY = [r[0] for r in RUNS]; LAB = {r[0]: r[3] for r in RUNS}
TH = {'openness': 'Openness', 'conscientiousness': 'Conscientiousness', 'extraversion': 'Extraversion', 'agreeableness': 'Agreeableness', 'neuroticism': 'Neuroticism'}
COLS = [TH[t] for t in TRAITS] + ['מאקרו']
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
paths = {k: os.path.join(runs_dir, r, 'predictions', t, 'predictions.jsonl') for k, r, t, _ in RUNS}
files = list(paths.values()) + [os.path.join(runs_dir, r, f) for r in ('main_v1', 'wc250', 'wc500', 'wc1000') for f in ('group_reference_scores.json', 'groups_private.jsonl', 'group_zeroshot_inputs.jsonl')]
H0 = {p: sha(p) for p in files}
# ---------------- load + validate
refs = {r['group_id']: r for r in load_json(os.path.join(runs_dir, 'main_v1', 'group_reference_scores.json'))}; ids = sorted(refs); n = len(ids)
Y = np.array([[refs[g][t] for t in TRAITS] for g in ids], float); gen = np.array([refs[g]['gender'] for g in ids])
base = load_json(os.path.join(runs_dir, 'main_v1', 'baseline_constants.json')); EXT = np.array([base['external_mean_all'][t] for t in TRAITS], float)
V = {'runs': {}, 'cross': {}}; P = {}; long_ids = {}
for k, r, t, lab in RUNS:
    recs = [json.loads(l) for l in open(paths[k], encoding='utf-8') if l.strip()]; rid = [x['username'] for x in recs]; st = load_json(os.path.join(os.path.dirname(paths[k]), 'run_status.json'))
    d = {x['username']: x for x in recs}; vals = [x['pred_scores'][tt] for x in recs for tt in TRAITS if tt in x['pred_scores']]
    inp = os.path.join(runs_dir, r, 'group_zeroshot_inputs.jsonl')
    V['runs'][k] = {'file': os.path.relpath(paths[k], runs_dir), 'sha256': H0[paths[k]], 'n_records': len(recs), 'n_unique_ids': len(set(rid)), 'ids_equal_expected': set(rid) == set(ids),
        'all_five_traits_each': all(set(x['pred_scores']) == set(TRAITS) for x in recs), 'n_values': len(vals), 'all_in_0_100': all(0 <= v <= 100 for v in vals), 'all_integer': all(float(v).is_integer() for v in vals),
        'scores_or_buckets_leaked_in_records': any(x['true_scores'] or x['buckets'] for x in recs), 'model_field': sorted({x['model'] for x in recs}), 'status': st.get('status'), 'predicted/expected': f"{st.get('predicted')}/{st.get('expected')}",
        'claude_cli_version': st.get('claude_cli_version'), 'model_alias_in_status': st.get('model_alias'), 'inputs_sha256_in_status': st.get('inputs_sha256'), 'inputs_sha256_now': sha(inp), 'inputs_unchanged_since_run': st.get('inputs_sha256') == sha(inp),
        'tokens_in_total': st.get('tokens_in'), 'tokens_out_total': st.get('tokens_out'), 'cost_usd_reported': st.get('cost_usd_reported'), 'started_utc': st.get('started_utc'), 'finished_utc': st.get('finished_utc'),
        'tokens_out_min_max': [min(x['tokens_out'] for x in recs), max(x['tokens_out'] for x in recs)], 'n_outputs_longer_than_json': sum(x['tokens_out'] > a.long_output_tokens for x in recs)}
    long_ids[k] = sorted(g for g, x in d.items() if x['tokens_out'] > a.long_output_tokens)
    P[k] = np.array([[d[g]['pred_scores'][tt] for tt in TRAITS] for g in ids], float)
refsha = {r: sha(os.path.join(runs_dir, r, 'group_reference_scores.json')) for r in ('main_v1', 'wc250', 'wc500', 'wc1000')}
mem = {r: [sorted(m['username'] for m in g['members']) for g in sorted((json.loads(l) for l in open(os.path.join(runs_dir, r, 'groups_private.jsonl'), encoding='utf-8')), key=lambda g: g['group_id'])] for r in refsha}
V['cross'] = {'reference_scores_identical_across_runs': len(set(refsha.values())) == 1, 'group_membership_identical_across_runs': all(mem[r] == mem['main_v1'] for r in mem), 'n_groups': n, 'n_participants': sum(len(m) for m in mem['main_v1']),
              'groups_by_gender': {g: int((gen == g).sum()) for g in sorted(set(gen))}, 'long_output_groups_by_run': long_ids}
wpu = {}
for k, r, t, _ in RUNS:
    gp = [json.loads(l) for l in open(os.path.join(runs_dir, r, 'groups_private.jsonl'), encoding='utf-8')]; ws = [m['words'] for g in gp for m in g['members']]
    wpu[k] = {'words_per_user_mean': float(np.mean(ws)), 'words_per_user_median': float(np.median(ws)), 'words_per_group_mean': float(np.mean([g['actual_words'] for g in gp])), 'words_per_group_median': float(np.median([g['actual_words'] for g in gp])), 'groups_with_user_below_90pct_budget': sorted({g['group_id'] for g in gp for m in g['members'] if m['words'] < 0.9 * int(r.replace('wc', '').replace('main_v1', '100'))})}
P['ens'] = (P['b100'] + P['b100r']) / 2
# ---------------- statistics
def ranks(x):
    if _rd is not None: return _rd(x, axis=1)
    o = np.empty_like(x)
    for b in range(x.shape[0]):
        for j in range(x.shape[2]): _, inv, cnt = np.unique(x[b, :, j], return_inverse=True, return_counts=True); o[b, :, j] = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return o
def corr(x, z):
    x = x - x.mean(1, keepdims=True); z = z - z.mean(1, keepdims=True); den = np.sqrt((x * x).sum(1) * (z * z).sum(1)); 
    with np.errstate(all='ignore'): return np.where(den > 0, (x * z).sum(1) / den, np.nan)
def mac(m): return np.concatenate([m, np.nanmean(m, axis=1, keepdims=True)], axis=1)
def stats(Yf, Pf, IDX, rank=True):
    y, p = Yf[IDX], Pf[IDX]; e = p - y; pr = corr(y, p); bias = e.mean(1); sdp = p.std(1, ddof=1); sdy = y.std(1, ddof=1)
    with np.errstate(all='ignore'): ratio = sdp / sdy
    d = {'pearson': mac(pr), 'mae': mac(np.abs(e).mean(1)), 'rmse': mac(np.sqrt((e * e).mean(1))), 'bias': mac(bias), 'abs_bias': mac(np.abs(bias)), 'sd_pred': mac(sdp), 'sd_ref': mac(sdy), 'sd_ratio': mac(ratio), 'slope': mac(pr * ratio)}
    if rank: d['spearman'] = mac(corr(ranks(y), ranks(p)))
    return d
def boot_idx(mask, B, seed):
    rng = np.random.default_rng(seed); parts = []
    for g in sorted(set(gen[mask])): s = np.where(mask & (gen == g))[0]; parts.append(s[rng.integers(0, len(s), (B, len(s)))])
    return np.concatenate(parts, axis=1)
def ci(a_): return np.nanpercentile(a_, [2.5, 97.5], axis=0)
FULL = np.arange(n)[None, :]
def holm(pv):
    pv = np.asarray(pv, float); o = np.argsort(pv); h = np.empty(len(pv)); m = 0.0
    for r, i in enumerate(o): m = max(m, min(1.0, (len(pv) - r) * pv[i])); h[i] = m
    return h
PAIRS = [('100→250', 'b100', 'b250'), ('250→500', 'b250', 'b500'), ('500→1000', 'b500', 'b1000'), ('100→1000', 'b100', 'b1000'), ('חזרה (רעש מודל)', 'b100', 'b100r'), ('100 חזרה→1000', 'b100r', 'b1000'), ('100 ממוצע שתי הרצות→1000', 'ens', 'b1000')]
PRIMARY = ['100→250', '250→500', '500→1000', '100→1000']; PM = ('pearson', 'mae', 'rmse', 'spearman', 'abs_bias', 'sd_ratio', 'bias')
def subset(mask, name):
    IDX = boot_idx(mask, a.boot, a.seed); S = {'n': int(mask.sum()), 'run': {}, 'pair': {}, 'base': {}}
    for k in KEY + ['ens']: S['run'][k] = {'pt': stats(Y, P[k], FULL[:, mask]), 'boot': stats(Y, P[k], IDX)}
    for k in KEY + ['ens']: S['run'][k]['ci'] = {m: ci(v) for m, v in S['run'][k]['boot'].items()}
    for bn, c in (('constant_50', np.full((n, 5), 50.0)), ('external_mean_all', np.tile(EXT, (n, 1)))):
        bs = stats(Y, c, IDX, rank=False); pt = stats(Y, c, FULL[:, mask], rank=False); S['base'][bn] = {'pt': pt, 'boot': bs}
    for pn, A, B_ in PAIRS:
        d = {}
        for m in PM:
            pt = S['run'][B_]['pt'][m] - S['run'][A]['pt'][m]; bs = S['run'][B_]['boot'][m] - S['run'][A]['boot'][m]; d[m] = {'delta': pt[0], 'ci': ci(bs)}
        ya = np.abs(P[B_][IDX] - P[A][IDX]).mean(1); d['mean_abs_pred_change'] = {'delta': mac(np.abs(P[B_][mask] - P[A][mask]).mean(0, keepdims=True))[0], 'ci': ci(mac(ya))}
        S['pair'][pn] = d
    return S
masks = {'all40': np.ones(n, bool), 'gender_m': gen == 'm', 'gender_f': gen == 'f', 'excl_grp10_001_020': ~np.isin(np.array(ids), ['grp10_001', 'grp10_020'])}
longset = sorted({g for v in long_ids.values() for g in v}); masks['excl_long_output_groups'] = ~np.isin(np.array(ids), longset)
SUB = {k: subset(m, k) for k, m in masks.items()}
# baselines paired
BASEDELTA = {}
for bn in ('constant_50', 'external_mean_all'):
    for k in KEY:
        for m in ('mae', 'rmse'):
            bs = SUB['all40']['run'][k]['boot'][m] - SUB['all40']['base'][bn]['boot'][m]; BASEDELTA[(bn, k, m)] = (SUB['all40']['run'][k]['pt'][m][0] - SUB['all40']['base'][bn]['pt'][m][0], ci(bs))
# ---------------- tests (all 40 groups, two-sided paired swap permutation)
rng = np.random.default_rng(a.seed + 1); Bp = a.perm; TEST = {}
for pn, A, B_ in PAIRS:
    sw = rng.random((Bp, n, 1)) < 0.5; PA = np.where(sw, P[B_][None], P[A][None]); PB = np.where(sw, P[A][None], P[B_][None]); res = {}
    yb = np.broadcast_to(Y[None], PA.shape)
    for m, fn in (('pearson', lambda p_: mac(corr(yb, p_))), ('mae', lambda p_: mac(np.abs(p_ - yb).mean(1))), ('rmse', lambda p_: mac(np.sqrt(((p_ - yb) ** 2).mean(1))))):
        dnull = fn(PB) - fn(PA); dobs = SUB['all40']['pair'][pn][m]['delta']
        res[m] = (1 + (np.abs(dnull) >= np.abs(dobs)[None] - 1e-12).sum(0)) / (Bp + 1)
    TEST[pn] = res
fam = [(pn, m) for pn in PRIMARY for m in ('pearson', 'mae')]; hp = holm([TEST[pn][m][5] for pn, m in fam]); HOLM_PRIMARY = {f: h for f, h in zip(fam, hp)}
fam2 = [(pn, m, j) for pn in PRIMARY for m in ('pearson', 'mae') for j in range(5)]; hp2 = holm([TEST[pn][m][j] for pn, m, j in fam2]); HOLM_TRAIT = {f: h for f, h in zip(fam2, hp2)}
# permutation vs zero per run (two-sided), association with the reference
ZERO = {}
for k in KEY:
    perm = np.argsort(rng.random((Bp, n)), axis=1); pr = corr(np.broadcast_to(Y[None], (Bp, n, 5)), P[k][perm]); obs = mac(corr(Y[None], P[k][None]))[0]; pv = mac(np.nan_to_num(pr))  # perm of preds
    nl = (1 + (np.abs(mac(pr)) >= np.abs(obs)[None] - 1e-12).sum(0)) / (Bp + 1); ZERO[k] = {'p_two_sided': nl[:5], 'p_holm_5traits': holm(nl[:5]), 'p_macro': nl[5], 'r': obs}
# ---------------- stability
d = P['b100r'] - P['b100']; ad = np.abs(d)
STAB = {'exact_agreement_per_trait': (d == 0).mean(0), 'exact_agreement_overall': float((d == 0).mean()), 'groups_all_five_identical': int((d == 0).all(1).sum()), 'mean_abs_diff_per_trait': ad.mean(0), 'median_abs_diff_per_trait': np.median(ad, 0), 'max_abs_diff_per_trait': ad.max(0),
        'mean_abs_diff_overall': float(ad.mean()), 'median_abs_diff_overall': float(np.median(ad)), 'max_abs_diff_overall': float(ad.max()), 'share_within_1': float((ad <= 1).mean()), 'share_within_2': float((ad <= 2).mean()), 'share_within_5': float((ad <= 5).mean()),
        'mean_signed_diff_rerun_minus_main': d.mean(0), 'sd_of_diff_per_trait': d.std(0, ddof=1), 'per_group_mean_abs_diff': ad.mean(1), 'group_ids': ids}
pr_ = [float(np.corrcoef(P['b100'][:, j], P['b100r'][:, j])[0, 1]) for j in range(5)]; sp_ = [float(np.corrcoef(*[ranks(P[k][None])[0][:, j] for k in ('b100', 'b100r')])[0, 1]) for j in range(5)]
STAB['pearson_between_repeats'] = pr_ + [float(np.nanmean(pr_))]; STAB['spearman_between_repeats'] = sp_ + [float(np.nanmean(sp_))]
IDXa = SUB_IDX = boot_idx(masks['all40'], a.boot, a.seed); bsr = []
for b in range(0, a.boot):
    ix = IDXa[b]; bsr.append([np.corrcoef(P['b100'][ix, j], P['b100r'][ix, j])[0, 1] for j in range(5)])
bsr = np.array(bsr); STAB['pearson_between_repeats_ci'] = ci(mac(bsr)); STAB['icc_note'] = 'Pearson between the two repeats measures agreement of the group ranking, not accuracy.'
g_hi = np.argsort(-ad.mean(1))[:5]; STAB['top5_unstable_groups'] = [(ids[i], float(ad.mean(1)[i]), gen[i]) for i in g_hi]
CHG = {pn: float(np.abs(P[B_] - P[A]).mean()) for pn, A, B_ in PAIRS}
# ---------------- output distribution descriptors
DESC = {k: {'distinct_values_per_trait': [int(len(set(P[k][:, j]))) for j in range(5)], 'pred_min': P[k].min(0), 'pred_max': P[k].max(0), 'share_in_40_60': (((P[k] >= 40) & (P[k] <= 60)).mean(0))} for k in KEY}
# ---------------- tables
f2 = lambda v, d=2: 'nan' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{d}f}'
def cell(S, k, m, j, d=2): r = S['run'][k]; return f"{f2(r['pt'][m][0][j], d)} [{f2(r['ci'][m][0][j], d)}, {f2(r['ci'][m][1][j], d)}]"
def dcell(dd, j, d=2): return f"{f2(dd['delta'][j], d)} [{f2(dd['ci'][0][j], d)}, {f2(dd['ci'][1][j], d)}]"
def table(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'
A40 = SUB['all40']; T = {}
T['validation'] = table(['הרצה', 'קובץ', 'sha256 (16 תווים ראשונים)', 'רשומות/ייחודיים', 'ציונים תקינים 0-100', 'מודל (alias)', 'סטטוס', 'קלט ללא שינוי', 'טוקני קלט', 'עלות מדווחת $'],
    [[LAB[k], V['runs'][k]['file'], V['runs'][k]['sha256'][:16], f"{V['runs'][k]['n_records']}/{V['runs'][k]['n_unique_ids']}", 'כן' if V['runs'][k]['all_in_0_100'] and V['runs'][k]['all_five_traits_each'] else 'לא', ','.join(V['runs'][k]['model_field']), V['runs'][k]['status'], 'כן' if V['runs'][k]['inputs_unchanged_since_run'] else 'לא', V['runs'][k]['tokens_in_total'], f2(V['runs'][k]['cost_usd_reported'], 2)] for k in KEY])
rows = []
for k in KEY:
    r = A40['run'][k]; rows.append([LAB[k], f"{wpu[k]['words_per_user_mean']:.0f}", f"{wpu[k]['words_per_group_mean']:.0f}/{wpu[k]['words_per_group_median']:.0f}", cell(A40, k, 'pearson', 5), cell(A40, k, 'spearman', 5), cell(A40, k, 'mae', 5, 1), cell(A40, k, 'rmse', 5, 1), cell(A40, k, 'sd_ratio', 5), cell(A40, k, 'abs_bias', 5, 1)])
rows.append(['בסיס: קבוע 50', '', '', '', '', f2(A40['base']['constant_50']['pt']['mae'][0][5], 1), f2(A40['base']['constant_50']['pt']['rmse'][0][5], 1), '', ''])
rows.append(['בסיס: ממוצע חיצוני', '', '', '', '', f2(A40['base']['external_mean_all']['pt']['mae'][0][5], 1), f2(A40['base']['external_mean_all']['pt']['rmse'][0][5], 1), '', ''])
T['summary'] = table(['מילים לאדם (תקציב)', 'ממוצע מילים בפועל לאדם', 'מילים לקבוצה (ממוצע/חציון)', 'Pearson מאקרו [CI]', 'Spearman מאקרו [CI]', 'MAE מאקרו [CI]', 'RMSE מאקרו [CI]', 'יחס סטיות תקן (תחזית/ייחוס), ממוצע תכונות', '|הטיה| ממוצעת'], rows)
T['stability'] = table(['מדד', *COLS],
    [['הסכמה מדויקת (אחוז)', *[f"{100 * x:.0f}%" for x in STAB['exact_agreement_per_trait']], f"{100 * STAB['exact_agreement_overall']:.0f}%"], ['הפרש מוחלט ממוצע', *[f2(x, 2) for x in STAB['mean_abs_diff_per_trait']], f2(STAB['mean_abs_diff_overall'])],
     ['הפרש מוחלט חציוני', *[f2(x, 1) for x in STAB['median_abs_diff_per_trait']], f2(STAB['median_abs_diff_overall'], 1)], ['הפרש מוחלט מקסימלי', *[f2(x, 0) for x in STAB['max_abs_diff_per_trait']], f2(STAB['max_abs_diff_overall'], 0)],
     ['Pearson בין שתי החזרות (בין קבוצות)', *[f2(x) for x in STAB['pearson_between_repeats']]], ['Spearman בין שתי החזרות', *[f2(x) for x in STAB['spearman_between_repeats']]],
     ['הפרש חתום ממוצע (חזרה פחות ראשונה)', *[f2(x) for x in STAB['mean_signed_diff_rerun_minus_main']], ''], ['סטיית תקן של ההפרש', *[f2(x) for x in STAB['sd_of_diff_per_trait']], '']])
pb = A40['pair']['חזרה (רעש מודל)']
T['stability_accuracy'] = table(['מדד מול הייחוס', 'הרצה ראשונה', 'חזרה', 'הפרש (חזרה פחות ראשונה) [CI]'], [[m_, cell(A40, 'b100', m, 5), cell(A40, 'b100r', m, 5), dcell(pb[m], 5)] for m, m_ in (('pearson', 'Pearson מאקרו'), ('spearman', 'Spearman מאקרו'), ('mae', 'MAE מאקרו'), ('rmse', 'RMSE מאקרו'))])
for m, nm, dg in (('pearson', 'Pearson', 2), ('spearman', 'Spearman', 2), ('mae', 'MAE', 1), ('rmse', 'RMSE', 1), ('bias', 'הטיה (תחזית פחות ייחוס)', 1), ('sd_ratio', 'יחס סטיות תקן תחזית/ייחוס', 2), ('slope', 'שיפוע (תחזית על ייחוס)', 2)):
    T['trait_' + m] = table(['תכונה'] + [LAB[k] for k in KEY], [[c] + [cell(A40, k, m, j, dg) for k in KEY] for j, c in enumerate(COLS)])
T['sd_abs'] = table(['תכונה', 'סטיית תקן ייחוס'] + [f'סטיית תקן תחזית {LAB[k]}' for k in KEY], [[TH[t], f2(A40['run']['b100']['pt']['sd_ref'][0][j], 1)] + [f2(A40['run'][k]['pt']['sd_pred'][0][j], 1) for k in KEY] for j, t in enumerate(TRAITS)])
T['desc'] = table(['תכונה'] + [f'{LAB[k]}: ערכים שונים / טווח / בתוך 40-60' for k in KEY], [[TH[t]] + [f"{DESC[k]['distinct_values_per_trait'][j]} / {DESC[k]['pred_min'][j]:.0f}-{DESC[k]['pred_max'][j]:.0f} / {100 * DESC[k]['share_in_40_60'][j]:.0f}%" for k in KEY] for j, t in enumerate(TRAITS)])
rows = []
for bn, nm in (('constant_50', 'קבוע 50'), ('external_mean_all', 'ממוצע חיצוני')):
    for k in KEY:
        dm, cm_ = BASEDELTA[(bn, k, 'mae')]; dr, cr = BASEDELTA[(bn, k, 'rmse')]; rows.append([nm, LAB[k], f"{f2(dm[5], 2)} [{f2(cm_[0][5])}, {f2(cm_[1][5])}]", f"{f2(dr[5], 2)} [{f2(cr[0][5])}, {f2(cr[1][5])}]"])
T['baselines'] = table(['בסיס', 'תקציב', 'ΔMAE מאקרו (מודל פחות בסיס) [CI]', 'ΔRMSE מאקרו [CI]'], rows)
rows = []
for bn, nm in (('constant_50', 'קבוע 50'), ('external_mean_all', 'ממוצע חיצוני')):
    for k in ('b100', 'b1000'):
        rows.append([nm, LAB[k]] + [f"{f2(BASEDELTA_T[0][j], 1)}" if False else f"{f2((A40['run'][k]['pt']['mae'][0][j] - A40['base'][bn]['pt']['mae'][0][j]), 1)}" for j in range(6)])
T['baselines_trait'] = table(['בסיס', 'תקציב'] + [f'ΔMAE {c}' for c in COLS], rows)
rows = []
for pn, A_, B_ in PAIRS:
    dd = A40['pair'][pn]; t_ = TEST[pn]; pr_ = pn in PRIMARY
    rows.append([pn, dcell(dd['pearson'], 5), f2(t_['pearson'][5], 4), f2(HOLM_PRIMARY[(pn, 'pearson')], 3) if pr_ else '-', dcell(dd['mae'], 5), f2(t_['mae'][5], 4), f2(HOLM_PRIMARY[(pn, 'mae')], 3) if pr_ else '-', dcell(dd['rmse'], 5), dcell(dd['spearman'], 5), dcell(dd['sd_ratio'], 5), dcell(dd['abs_bias'], 5), f2(dd['mean_abs_pred_change']['delta'][5], 2)])
T['pairs_macro'] = table(['מעבר (חדש פחות בסיס)', 'ΔPearson [CI]', 'p דו-צדדי', 'p Holm', 'ΔMAE [CI]', 'p דו-צדדי', 'p Holm', 'ΔRMSE [CI]', 'ΔSpearman [CI]', 'Δיחס SD [CI]', 'Δ|הטיה| [CI]', 'שינוי מוחלט ממוצע בתחזית'], rows)
for pn, A_, B_ in PAIRS:
    dd = A40['pair'][pn]; pr_ = pn in PRIMARY
    T['pair_trait_' + pn] = table(['תכונה', 'ΔPearson [CI]', 'p', 'p Holm (40 בדיקות, חקרני)', 'ΔMAE [CI]', 'p', 'p Holm (40, חקרני)', 'ΔSpearman [CI]', 'Δהטיה חתומה [CI]', 'Δיחס SD [CI]'],
        [[c, dcell(dd['pearson'], j), f2(TEST[pn]['pearson'][j], 4), f2(HOLM_TRAIT[(pn, 'pearson', j)], 3) if pr_ and j < 5 else '-', dcell(dd['mae'], j), f2(TEST[pn]['mae'][j], 4), f2(HOLM_TRAIT[(pn, 'mae', j)], 3) if pr_ and j < 5 else '-', dcell(dd['spearman'], j), dcell(dd['bias'], j), dcell(dd['sd_ratio'], j)] for j, c in enumerate(COLS)])
nz = ref = None
rows = []; noise = A40['pair']['חזרה (רעש מודל)']
for pn in ('100→250', '250→500', '500→1000', '100→1000'):
    dd = A40['pair'][pn]; rows.append([pn, f2(dd['pearson']['delta'][5]), f"{abs(dd['pearson']['delta'][5]) / max(abs(noise['pearson']['delta'][5]), 1e-9):.1f}", f2(dd['mae']['delta'][5]), f"{abs(dd['mae']['delta'][5]) / max(abs(noise['mae']['delta'][5]), 1e-9):.1f}", f2(CHG[pn]), f"{CHG[pn] / CHG['חזרה (רעש מודל)']:.1f}"])
rows.append(['חזרה (רעש מודל)', f2(noise['pearson']['delta'][5]), '1.0', f2(noise['mae']['delta'][5]), '1.0', f2(CHG['חזרה (רעש מודל)']), '1.0'])
T['noise'] = table(['מעבר', 'ΔPearson מאקרו', 'יחס לרעש (|Δ|/|Δ חזרה|)', 'ΔMAE מאקרו', 'יחס לרעש', 'שינוי מוחלט ממוצע בתחזיות', 'יחס לרעש'], rows)
for sn, nm in (('gender_m', 'גברים (m) - תיאורי'), ('gender_f', 'נשים (f) - תיאורי'), ('excl_grp10_001_020', 'ללא grp10_001 ו-grp10_020 (38 קבוצות)'), ('excl_long_output_groups', f'ללא קבוצות עם פלט ארוך מהצפוי ({len(longset)} קבוצות מוחרגות)')):
    S = SUB[sn]; T['sub_' + sn] = f"#### {nm} (n={S['n']})\n\n" + table(['תקציב', 'Pearson מאקרו [CI]', 'MAE מאקרו [CI]', 'RMSE מאקרו', 'יחס SD ממוצע', '|הטיה| ממוצעת'] + [f'Pearson {TH[t][:4]}' for t in TRAITS],
        [[LAB[k], cell(S, k, 'pearson', 5), cell(S, k, 'mae', 5, 1), f2(S['run'][k]['pt']['rmse'][0][5], 1), f2(S['run'][k]['pt']['sd_ratio'][0][5]), f2(S['run'][k]['pt']['abs_bias'][0][5], 1)] + [f2(S['run'][k]['pt']['pearson'][0][j]) for j in range(5)] for k in KEY]) \
        + '\n' + table(['מעבר', 'ΔPearson מאקרו [CI]', 'ΔMAE מאקרו [CI]', 'Δיחס SD [CI]', 'Δ|הטיה| [CI]'], [[pn, dcell(S['pair'][pn]['pearson'], 5), dcell(S['pair'][pn]['mae'], 5), dcell(S['pair'][pn]['sd_ratio'], 5), dcell(S['pair'][pn]['abs_bias'], 5)] for pn in ('100→250', '250→500', '500→1000', '100→1000', 'חזרה (רעש מודל)')])
T['zero'] = table(['תקציב', *[f'p {TH[t][:4]} (Holm)' for t in TRAITS], 'p מאקרו'], [[LAB[k]] + [f"{f2(ZERO[k]['p_two_sided'][j], 3)} ({f2(ZERO[k]['p_holm_5traits'][j], 3)})" for j in range(5)] + [f2(ZERO[k]['p_macro'], 4)] for k in KEY])
T['words'] = table(['תקציב', 'מילים לאדם: ממוצע/חציון', 'מילים לקבוצה: ממוצע/חציון', 'קבוצות עם משתמש מתחת ל-90% מהתקציב', 'פלטים ארוכים מ-JSON בלבד', 'קבוצות עם פלט ארוך'], [[LAB[k], f"{wpu[k]['words_per_user_mean']:.0f}/{wpu[k]['words_per_user_median']:.0f}", f"{wpu[k]['words_per_group_mean']:.0f}/{wpu[k]['words_per_group_median']:.0f}", ', '.join(wpu[k]['groups_with_user_below_90pct_budget']) or '-', V['runs'][k]['n_outputs_longer_than_json'], ', '.join(long_ids[k]) or '-'] for k in KEY])
open(os.path.join(out, 'tables_sensitivity.md'), 'w', encoding='utf-8').write('\n\n'.join(f'<!-- {k} -->\n{v}' for k, v in T.items()))
# ---------------- JSON
def js(o):
    if isinstance(o, dict): return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [js(v) for v in o]
    if isinstance(o, np.ndarray): return js(o.tolist())
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
R = {'validation': V, 'words': wpu, 'stability': STAB, 'prediction_change_mean_abs': CHG, 'zero_tests': ZERO, 'descriptors': DESC, 'tests_raw_p': TEST, 'holm_primary': {f'{k[0]}|{k[1]}': v for k, v in HOLM_PRIMARY.items()}, 'holm_trait_exploratory': {f'{k[0]}|{k[1]}|{TRAITS[k[2]]}': v for k, v in HOLM_TRAIT.items()},
     'subsets': {s: {'n': S['n'], 'run': {k: {'pt': S['run'][k]['pt'], 'ci95': S['run'][k]['ci']} for k in S['run']}, 'pair': S['pair']} for s, S in SUB.items()},
     'baseline_deltas': {f'{b}|{k}|{m}': {'delta': v[0], 'ci95': v[1]} for (b, k, m), v in BASEDELTA.items()}, 'settings': {'boot': a.boot, 'perm': a.perm, 'seed': a.seed, 'columns': COLS}}
json.dump(js(R), open(os.path.join(out, 'sensitivity_results.json'), 'w'), indent=1)
# ---------------- plots
C = {'b': '#257de0', 'o': '#f47230', 'a': '#00b894', 'g': '#999999', 'grid': '#e6e6e6'}
xw = {k: wpu[k]['words_per_user_mean'] for k in KEY}; KM = ['b100', 'b250', 'b500', 'b1000']
def panels(metric, fname, title, ylab, hline=None, base=None, ylim=None):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), facecolor='white'); ax = ax.ravel()
    for j in range(6):
        for k in KM:
            r = A40['run'][k]; v = r['pt'][metric][0][j]; ax[j].errorbar(xw[k], v, yerr=[[v - r['ci'][metric][0][j]], [r['ci'][metric][1][j] - v]], fmt='o', color=C['b'], capsize=3, ms=6)
        ax[j].plot([xw[k] for k in KM], [A40['run'][k]['pt'][metric][0][j] for k in KM], color=C['b'], lw=1.2, alpha=.6)
        r = A40['run']['b100r']; v = r['pt'][metric][0][j]; ax[j].errorbar(xw['b100r'] * 1.05, v, yerr=[[v - r['ci'][metric][0][j]], [r['ci'][metric][1][j] - v]], fmt='s', color=C['o'], capsize=3, ms=6)
        if hline is not None: ax[j].axhline(hline, color=C['g'], lw=1)
        if base:
            for bn, col, lb in (('constant_50', C['g'], 'קבוע 50'), ('external_mean_all', C['a'], 'ממוצע חיצוני')): ax[j].axhline(A40['base'][bn]['pt'][metric][0][j], color=col, ls='--', lw=1.2, label=lb[::-1] if False else bn)
            if j == 0: ax[j].legend(frameon=False, fontsize=8)
        ax[j].set_xscale('log'); ax[j].set_xticks([100, 250, 500, 1000]); ax[j].set_xticklabels(['100', '250', '500', '1000']); ax[j].set_title(('macro' if j == 5 else TH[TRAITS[j]]), fontsize=11); ax[j].grid(color=C['grid'], lw=.6); ax[j].set_xlabel('mean words per user'); ax[j].set_ylabel(ylab)
        if ylim: ax[j].set_ylim(*ylim)
    fig.suptitle(title + '  (blue: word-budget runs; orange square: exact repeat of the 100-word run; bars: 95% paired bootstrap over 40 groups)', fontsize=10); plt.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(os.path.join(out, fname), dpi=140); plt.close(fig)
panels('pearson', 'plot_pearson_by_budget.png', 'Pearson r with reference', 'Pearson r', hline=0)
panels('mae', 'plot_mae_by_budget.png', 'MAE (score points)', 'MAE', base=True)
panels('sd_ratio', 'plot_compression_by_budget.png', 'SD(pred)/SD(reference); 1 = no compression', 'SD ratio', hline=1)
panels('bias', 'plot_bias_by_budget.png', 'Bias = mean(pred - reference), score points', 'bias', hline=0)
fig, ax = plt.subplots(1, 5, figsize=(16, 3.6), facecolor='white'); jr = np.random.default_rng(1)
for j in range(5):
    x, z = P['b100'][:, j] + jr.uniform(-.25, .25, n), P['b100r'][:, j] + jr.uniform(-.25, .25, n); ax[j].scatter(x, z, s=18, color=C['b'], alpha=.7, edgecolor='white', lw=.5); lo, hi = min(P['b100'][:, j].min(), P['b100r'][:, j].min()) - 2, max(P['b100'][:, j].max(), P['b100r'][:, j].max()) + 2
    ax[j].plot([lo, hi], [lo, hi], color=C['g'], lw=1); ax[j].set_title(f"{TH[TRAITS[j]]}  r={STAB['pearson_between_repeats'][j]:.2f}", fontsize=10); ax[j].set_xlabel('first run'); ax[j].set_ylabel('repeat'); ax[j].grid(color=C['grid'], lw=.6)
fig.suptitle('Stability: identical prompts, two runs (small jitter added, predictions are integers)', fontsize=10); plt.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(os.path.join(out, 'plot_stability_repeat_scatter.png'), dpi=140); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), facecolor='white')
for q, (m, nm) in enumerate((('pearson', 'Δ Pearson'), ('mae', 'Δ MAE'))):
    ypos = np.arange(6)[::-1]
    for j in range(6):
        for off, pn, col, mk in ((.18, '100→1000', C['b'], 'o'), (-.18, 'חזרה (רעש מודל)', C['o'], 's')):
            dd = A40['pair'][pn][m]; v = dd['delta'][j]; ax[q].errorbar(v, ypos[j] + off, xerr=[[v - dd['ci'][0][j]], [dd['ci'][1][j] - v]], fmt=mk, color=col, capsize=3, ms=5)
    ax[q].axvline(0, color=C['g'], lw=1); ax[q].set_yticks(ypos); ax[q].set_yticklabels([TH[t] for t in TRAITS] + ['macro']); ax[q].set_title(nm, fontsize=11); ax[q].grid(axis='x', color=C['grid'], lw=.6)
fig.suptitle('blue: 1000 minus 100 words; orange: repeat minus first run (model noise); bars: 95% paired bootstrap', fontsize=10); plt.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(os.path.join(out, 'plot_change_vs_model_noise.png'), dpi=140); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(11, 4), facecolor='white')
for q, (m, nm) in enumerate((('pearson', 'macro Pearson'), ('mae', 'macro MAE'))):
    for sn, col, off in (('gender_m', C['b'], 0.97), ('gender_f', C['o'], 1.03)):
        S = SUB[sn]; xs = [xw[k] * off for k in KM]; vs = [S['run'][k]['pt'][m][0][5] for k in KM]; lo = [vs[i] - S['run'][k]['ci'][m][0][5] for i, k in enumerate(KM)]; hi = [S['run'][k]['ci'][m][1][5] - vs[i] for i, k in enumerate(KM)]
        ax[q].errorbar(xs, vs, yerr=[lo, hi], fmt='o-', color=col, capsize=3, ms=5, lw=1.2, label={'gender_m': 'm (n=20)', 'gender_f': 'f (n=20)'}[sn])
    if m == 'pearson': ax[q].axhline(0, color=C['g'], lw=1)
    ax[q].set_xscale('log'); ax[q].set_xticks([100, 250, 500, 1000]); ax[q].set_xticklabels(['100', '250', '500', '1000']); ax[q].set_title(nm + ' (descriptive subgroup analysis)', fontsize=10); ax[q].legend(frameon=False); ax[q].grid(color=C['grid'], lw=.6); ax[q].set_xlabel('mean words per user')
plt.tight_layout(); fig.savefig(os.path.join(out, 'plot_gender_by_budget.png'), dpi=140); plt.close(fig)
# ---------------- verify nothing changed
H1 = {p: sha(p) for p in files}; same = H0 == H1
json.dump({'all_input_files_unchanged_during_analysis': same, 'hashes': {os.path.relpath(p, runs_dir): h for p, h in H1.items()}}, open(os.path.join(out, 'hash_check.json'), 'w'), indent=1)
print('done', out, '| files unchanged:', same, '| long-output groups:', longset)
