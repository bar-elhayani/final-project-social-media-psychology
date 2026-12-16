#!/usr/bin/env python3
"""Build (never run) every experiment of the sensitivity matrix.
  python3 build_variants.py [--only id1,id2] [--force]
For each entry: prepare_groups.py with the entry's arguments (skipped if the run directory exists), then validate_groups.py.
Finally writes <work_dir>/runs/experiment_plan.json (counts and approximate tokens only; no private data)."""
import argparse, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, abspath, load_config, load_json
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('--only'); ap.add_argument('--force', action='store_true'); ap.add_argument('--revalidate', action='store_true')
ap.add_argument('--matrix', default=os.path.join(ROOT, 'benchmark', 'configs', 'opus_group_experiment_matrix_v1.json'))
a = ap.parse_args()
cfg = load_config(); runs = os.path.join(abspath(cfg['paths']['work_dir']), 'runs')
M = load_json(a.matrix); only = set(a.only.split(',')) if a.only else None
plan = []
for e in M['experiments']:
    if only and e['id'] not in only: continue
    d = os.path.join(runs, e['id'])
    if e['id'] != M['baseline_run'] and (a.force or not os.path.exists(d)):
        cmd = [sys.executable, os.path.join(HERE, 'prepare_groups.py'), '--run-name', e['id']] + e['args'] + (['--overwrite'] if a.force else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode: sys.exit(f'prepare failed for {e["id"]}:\n{r.stdout[-800:]}{r.stderr[-800:]}')
    if a.revalidate or not os.path.exists(os.path.join(d, 'validation_report.json')):
        subprocess.run([sys.executable, os.path.join(HERE, 'validate_groups.py'), '--run-name', e['id']], capture_output=True, text=True)   # full validation incl. raw re-scan
    man = load_json(os.path.join(d, 'run_manifest.json')); rep = load_json(os.path.join(d, 'validation_report.json'))
    I = [json.loads(l) for l in open(os.path.join(d, 'group_zeroshot_inputs.jsonl'), encoding='utf-8')]
    n = len(I); toks = [(len(r['system']) + len(r['prompt'])) // 4 for r in I]
    plan.append({'id': e['id'], 'priority': e['priority'], 'optional': bool(e.get('optional')), 'group': e['group'], 'changes': e['changes'], 'paired_with': e['paired_with'],
                 'n_groups': n, 'model_calls': n, 'group_size': man['resolved_parameters']['group_size'], 'words_per_user_target': man['resolved_parameters']['words_per_user'],
                 'words_per_group_median': rep['words']['group_median'], 'approx_tokens_per_call_median': int(sorted(toks)[len(toks) // 2]),
                 'approx_input_tokens_total': int(sum(toks)), 'validation_all_passed': rep['all_passed'], 'warnings': rep['warnings'],
                 'prediction_status': 'not_run'})
    print(f'{e["id"]:38s} groups={n:3d} words/group~{rep["words"]["group_median"]:7.0f} tok/call~{int(sorted(toks)[len(toks) // 2]):6d} validated={rep["all_passed"]}')
json.dump({'matrix': M['matrix_id'], 'experiments': plan}, open(os.path.join(runs, 'experiment_plan.json'), 'w'), indent=1)
