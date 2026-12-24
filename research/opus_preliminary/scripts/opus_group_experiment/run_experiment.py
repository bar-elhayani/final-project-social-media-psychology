#!/usr/bin/env python3
"""Safe wrapper around the ORIGINAL runner (scripts/opus_extremes_experiment/run_opus_cli.py, unchanged) for one prepared experiment.

  python3 run_experiment.py --run-name main_v1                 # DRY: validates everything, prints calls/tokens, calls nothing
  python3 run_experiment.py --run-name main_v1 --execute       # REAL model calls (Claude Code CLI, uses your login). Resumable.
  python3 run_experiment.py --run-name main_v1 --execute --tag rerun   # repeat the same inputs (model-variance measurement)

Guarantees: refuses to start unless validation_report.json says all checks passed; predictions go to
<run>/predictions/<tag>_<model>/predictions.jsonl in APPEND mode (the runner skips group ids that already have a prediction,
so a resumed run never repeats a successful request); a stored hash of the inputs makes the wrapper refuse to resume if the
inputs changed; nothing is ever truncated or overwritten; the run directory of an experiment is never recreated here."""
import argparse, datetime, hashlib, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, abspath, load_config, load_json, file_sha256
RUNNER = os.path.join(ROOT, 'scripts', 'opus_extremes_experiment', 'run_opus_cli.py')
ap = argparse.ArgumentParser()
ap.add_argument('--run-name', required=True); ap.add_argument('--tag', default='main'); ap.add_argument('--model', default='opus')
ap.add_argument('--execute', action='store_true', help='actually call the model (omit for a dry run)')
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--timeout', type=int, default=600); ap.add_argument('--sleep', type=float, default=1.0)
ap.add_argument('--run-root', default=None); ap.add_argument('--runner', default=RUNNER)
a = ap.parse_args()
cfg = load_config(); run = os.path.join(a.run_root or os.path.join(abspath(cfg['paths']['work_dir']), 'runs'), a.run_name)
if not os.path.isdir(run): sys.exit(f'no such prepared run: {run}')
man = load_json(os.path.join(run, 'run_manifest.json')); val = load_json(os.path.join(run, 'validation_report.json'))
inp = os.path.join(run, 'group_zeroshot_inputs.jsonl')
if not val.get('all_passed'): sys.exit('validation_report.json does not show all checks passed: refusing to run')
if man.get('inputs_sha256') and man['inputs_sha256'] != file_sha256(inp): sys.exit('inputs file changed after preparation (hash mismatch): refusing to run')
rows = [json.loads(l) for l in open(inp, encoding='utf-8')]
bad = [r['username'] for r in rows if r['true_scores'] or r['buckets'] or not r['prompt'] or not r['system']]
if bad: sys.exit(f'inputs contain scores/buckets or empty prompts: {bad[:3]}')
odir = os.path.join(run, 'predictions', f'{a.tag}_{a.model}')
pred, status_p = os.path.join(odir, 'predictions.jsonl'), os.path.join(odir, 'run_status.json')
st = load_json(status_p) if os.path.exists(status_p) else {}
if st and st.get('inputs_sha256') != file_sha256(inp): sys.exit('a previous execution used different inputs: use a new --tag; nothing was changed')
done = set()
if os.path.exists(pred):
    for l in open(pred, encoding='utf-8'):
        if l.strip(): done.add(json.loads(l)['username'])
todo = [r for r in rows if r['username'] not in done]
if a.limit: todo = todo[:a.limit]
toks = [(len(r['system']) + len(r['prompt'])) // 4 for r in todo]
print(f'run {a.run_name} / {a.tag} / {a.model}: {len(rows)} groups, {len(done)} already predicted, {len(todo)} calls to make, ~{sum(toks)} input tokens (chars/4)')
if not a.execute:
    print('DRY RUN: no model call was made. Add --execute to run.'); sys.exit(0)
os.makedirs(odir, exist_ok=True)
now = lambda: datetime.datetime.utcnow().isoformat(timespec='seconds')  # noqa: E731
try: ver = subprocess.run(['claude', '--version'], capture_output=True, text=True, timeout=30).stdout.strip()
except Exception: ver = None
st.update({'experiment': a.run_name, 'tag': a.tag, 'model_alias': a.model, 'claude_cli_version': ver, 'inputs_sha256': file_sha256(inp),
           'runner': os.path.relpath(a.runner, ROOT), 'runner_sha256': file_sha256(a.runner),
           'generation_settings': 'claude -p --model <alias> --tools "" --system-prompt <system> --no-session-persistence --strict-mcp-config --disable-slash-commands --output-format json (no temperature option is exposed)',
           'started_utc': st.get('started_utc') or now(), 'last_started_utc': now(), 'status': 'running'})
json.dump(st, open(status_p, 'w'), indent=1)
cmd = [sys.executable, a.runner, '--inp', inp, '--out', pred, '--model', a.model, '--timeout', str(a.timeout), '--sleep', str(a.sleep), '--no-report'] + (['--limit', str(a.limit)] if a.limit else [])
r = subprocess.run(cmd)
recs = [json.loads(l) for l in open(pred, encoding='utf-8')] if os.path.exists(pred) else []
ids = {x['username'] for x in recs}
st.update({'finished_utc': now(), 'predicted': len(ids), 'expected': len(rows), 'tokens_in': sum(x.get('tokens_in', 0) for x in recs), 'tokens_out': sum(x.get('tokens_out', 0) for x in recs),
           'cost_usd_reported': sum(x.get('cost_usd_reported') or 0 for x in recs), 'status': 'complete' if len(ids) == len(rows) else 'partial', 'runner_exit_code': r.returncode})
json.dump(st, open(status_p, 'w'), indent=1)
print(f'status: {st["status"]} ({len(ids)}/{len(rows)}). Re-run the same command to resume.')
