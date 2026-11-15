#!/usr/bin/env python3
"""
Zero-shot Big Five labeling with Claude Opus through the Claude Code CLI (headless).
Uses your Claude Code login/subscription, no API key. Run it from a terminal on your Mac.
Expects data/pandora/zeroshot_inputs.jsonl (built by build_zero_shot_prompts.py).

  python3 run_opus_cli.py --limit 3        # small test first, prints token usage
  python3 run_opus_cli.py                  # full run, resumable (re-run to continue)
  python3 run_opus_cli.py --report-only    # recompute metrics from saved predictions

The model gets ONLY the prompt text. Labels stay in this script and are never sent.
"""
import argparse, json, os, re, subprocess, sys, time

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, '..', '..', 'data', 'pandora'))  # git-ignored folder


def call_claude(row, model, timeout):
    cmd = ['claude', '-p', '--model', model, '--tools', '',
           '--system-prompt', row['system'],
           '--no-session-persistence', '--strict-mcp-config',
           '--disable-slash-commands', '--output-format', 'json']
    p = subprocess.run(cmd, input=row['prompt'], capture_output=True, text=True, timeout=timeout)
    out = json.loads(p.stdout)
    if out.get('is_error'):
        raise RuntimeError(str(out.get('result'))[:300])
    return out


def parse_scores(text):
    m = re.search(r'\{.*?\}', text, re.S)
    d = json.loads(m.group(0))
    s = {t: float(d[t]) for t in TRAITS}
    if not all(0 <= v <= 100 for v in s.values()):
        raise ValueError('score out of range')
    return s


def run(args):
    rows = [json.loads(l) for l in open(args.inp, encoding='utf-8')]
    done = {}
    if os.path.exists(args.out):
        for l in open(args.out, encoding='utf-8'):
            r = json.loads(l)
            done[r['username']] = r
    todo = [r for r in rows if r['username'] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f'{len(rows)} users | {len(done)} done | running {len(todo)}')
    tot_in = tot_out = 0
    with open(args.out, 'a', encoding='utf-8') as f:
        for i, r in enumerate(todo, 1):
            for attempt in range(3):
                try:
                    out = call_claude(r, args.model, args.timeout)
                    pred = parse_scores(out['result'])
                    break
                except Exception as e:
                    msg = repr(e)[:200]
                    if re.search(r'(?i)limit|quota|usage', msg):
                        print('STOPPED (usage limit?):', msg, '\nRe-run later; progress is saved.')
                        return
                    print(f'  retry {attempt+1} for {r["username"]}: {msg}')
                    time.sleep(5)
            else:
                print('  FAILED', r['username']); continue
            u = out.get('usage', {})
            tin = u.get('input_tokens', 0) + u.get('cache_creation_input_tokens', 0) + u.get('cache_read_input_tokens', 0)
            tot_in += tin; tot_out += u.get('output_tokens', 0)
            rec = {'username': r['username'], 'buckets': r['buckets'], 'true_scores': r['true_scores'],
                   'pred_scores': pred, 'model': args.model, 'tokens_in': tin,
                   'tokens_out': u.get('output_tokens', 0), 'cost_usd_reported': out.get('total_cost_usd')}
            f.write(json.dumps(rec) + '\n'); f.flush()
            print(f'{i}/{len(todo)} {r["username"]} in={tin} out={u.get("output_tokens",0)}')
            time.sleep(args.sleep)
    if todo:
        print(f'avg tokens per user: in={tot_in/len(todo):.0f} out={tot_out/len(todo):.0f}')


def report(path):
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import roc_auc_score
    recs = [json.loads(l) for l in open(path, encoding='utf-8')]
    print(f'{len(recs)} predictions')
    macro = []
    for t in TRAITS:
        pairs = [(r['true_scores'][t], r['pred_scores'][t]) for r in recs if r['true_scores'].get(t) is not None]
        y, p = map(np.array, zip(*pairs))
        sub = [r for r in recs if f'{t}_high' in r['buckets'] or f'{t}_low' in r['buckets']]
        hi = np.array([f'{t}_high' in r['buckets'] for r in sub]); ps = np.array([r['pred_scores'][t] for r in sub])
        pr = pearsonr(y, p)[0]; macro.append(pr)
        print(f'{t:18s} n={len(y)} pearson={pr:.3f} spearman={spearmanr(y,p)[0]:.3f} '
              f'MAE={np.abs(y-p).mean():.1f} RMSE={np.sqrt(((y-p)**2).mean()):.1f} | '
              f'own-bucket n={len(sub)} AUC={roc_auc_score(hi,ps):.3f} acc@50={np.mean((ps>50)==hi):.3f}')
    print(f'macro Pearson over the five traits: {np.mean(macro):.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', default=os.path.join(DATA, 'zeroshot_inputs.jsonl'))
    ap.add_argument('--out', default=os.path.join(DATA, 'opus_zeroshot_predictions.jsonl'))
    ap.add_argument('--model', default='opus')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--timeout', type=int, default=240)
    ap.add_argument('--sleep', type=float, default=1.0)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--no-report', action='store_true', help='skip the PANDORA-style metrics (use for non-0-100 labels)')
    a = ap.parse_args()
    if not a.report_only:
        run(a)
    if os.path.exists(a.out) and not a.no_report:
        try:
            report(a.out)
        except ImportError as e:
            print(f'\nPredictions are saved. The metrics report needs extra packages ({e.name} missing).')
            print('Install with:  pip3 install numpy scipy scikit-learn   (or inside a venv),')
            print('then run:      python3 run_opus_cli.py --report-only')
