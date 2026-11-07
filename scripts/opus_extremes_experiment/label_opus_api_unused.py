"""
NOT USED for the reported results (it needs a paid API key; the final run used run_opus_cli.py).
Kept for completeness. Its evaluate() was only tested on mock predictions.

Blind-label the 250 PANDORA users with Claude Opus and compare to self-report scores.
Run in Google Colab. API key: Colab left sidebar -> Secrets (key icon) -> add
ANTHROPIC_API_KEY and enable notebook access. Do not paste the key into the code.
"""
import json, os, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed

IN_JSONL   = '/content/drive/MyDrive/pandora_extremes_v2.jsonl'
OUT_PRED   = '/content/drive/MyDrive/pandora_extremes_v2_opus_predictions.jsonl'
OUT_REPORT = '/content/drive/MyDrive/pandora_extremes_v2_opus_report.json'
MODEL      = 'claude-opus-5-5'
WORKERS    = 4
TRAITS     = ['openness', 'conscientiousness', 'extraversion',
              'agreeableness', 'neuroticism']

PROMPT = """Below are Reddit comments written by one anonymous user.
Estimate this person's Big Five personality scores from the writing alone.

Scale: each trait is a percentile from 0 to 100 (50 = average person, 100 = higher than
almost everyone, 0 = lower than almost everyone). Use the full range when the evidence
supports it. Traits: openness, conscientiousness, extraversion, agreeableness, neuroticism.

Reply with ONLY a JSON object, no other text, in this exact form:
{{"openness": <number>, "conscientiousness": <number>, "extraversion": <number>, "agreeableness": <number>, "neuroticism": <number>}}

Comments:
{comments}"""


def build_prompt(texts):
    return PROMPT.format(comments='\n\n'.join(f'[{i+1}] {t}' for i, t in enumerate(texts)))


def parse_scores(reply):
    m = re.search(r'\{.*?\}', reply, re.S)
    d = json.loads(m.group(0))
    out = {t: float(d[t]) for t in TRAITS}
    if not all(0 <= v <= 100 for v in out.values()):
        raise ValueError(f'score out of range: {out}')
    return out


def predict_one(client, row, retries=4):
    # username and true scores are NOT sent to the model
    prompt = build_prompt(row['texts'])
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=300,
                messages=[{'role': 'user', 'content': prompt}])
            return parse_scores(resp.content[0].text)
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 2)


def run_labeling():
    import anthropic
    from google.colab import userdata
    client = anthropic.Anthropic(api_key=userdata.get('ANTHROPIC_API_KEY'))
    rows = [json.loads(l) for l in open(IN_JSONL, encoding='utf-8')]
    done = {}
    if os.path.exists(OUT_PRED):
        for l in open(OUT_PRED, encoding='utf-8'):
            r = json.loads(l)
            done[r['username']] = r
    todo = [r for r in rows if r['username'] not in done]
    print(f'{len(rows)} users, {len(done)} already done, {len(todo)} to run')
    with open(OUT_PRED, 'a', encoding='utf-8') as f, ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(predict_one, client, r): r for r in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            try:
                pred = fut.result()
            except Exception as e:
                print('FAILED', r['username'], repr(e)[:150])
                continue
            rec = {'username': r['username'], 'buckets': r['buckets'],
                   'true_scores': r['true_scores'], 'pred_scores': pred}
            f.write(json.dumps(rec) + '\n'); f.flush()
            done[r['username']] = rec
            if n % 10 == 0:
                print(f'{n}/{len(todo)}')
    return list(done.values())


def evaluate(recs):
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    report = {'n_users': len(recs), 'per_trait': {}}
    for t in TRAITS:
        y = np.array([r['true_scores'][t] for r in recs], float)
        p = np.array([r['pred_scores'][t] for r in recs], float)
        ok = ~np.isnan(y)
        y, p = y[ok], p[ok]
        sub = [r for r in recs if (t + '_high') in r['buckets'] or (t + '_low') in r['buckets']]
        hi = np.array([(t + '_high') in r['buckets'] for r in sub])
        ps = np.array([r['pred_scores'][t] for r in sub])
        thr = np.median(ps)  # also report fixed threshold 50
        report['per_trait'][t] = {
            'n_all': int(len(y)),
            'pearson_all': float(pearsonr(y, p)[0]),
            'spearman_all': float(spearmanr(y, p)[0]),
            'mae_all': float(np.mean(np.abs(y - p))),
            'n_extreme': int(len(sub)),
            'extreme_acc_thr50': float(np.mean((ps > 50) == hi)),
            'extreme_acc_median_thr': float(np.mean((ps > thr) == hi)),
            'extreme_mean_pred_high': float(ps[hi].mean()),
            'extreme_mean_pred_low': float(ps[~hi].mean()),
        }
    return report


if __name__ == '__main__':
    recs = run_labeling()
    rep = evaluate(recs)
    json.dump(rep, open(OUT_REPORT, 'w'), indent=2)
    print(json.dumps(rep, indent=2))
