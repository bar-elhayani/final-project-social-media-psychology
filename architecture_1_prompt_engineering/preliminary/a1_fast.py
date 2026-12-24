"""A1 preliminary results: C1 and C2 (prompt v1, unchanged) on the shared Test split.

Deliberate deviation from the validation -> freeze -> test order, for a preliminary report only.
Writes to its own private directory and never touches runs/. Resumable; safe to run as shards.

  run:    python a1_fast.py run SHARD NSHARDS
  report: python a1_fast.py report
"""
import os, random, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.getcwd())
import numpy as np
from common import T, CFG, read, save, sha, digest, ROOT
from benchmark import Benchmark
from experiment import Session, Invalid, now
from pipeline import predict
from evaluate import matrix, metrics, interval

DIGEST = os.getenv('A1_DIGEST', '2decd42502772b36051835032ec66a26d331fc0b3e2826faae01f319b7bf7962')
PRIVATE = Path(os.getenv('A1_PRIVATE', str(Path.home() / 'traitscope-a1/private')))
MANIFEST = Path(os.getenv('A1_MANIFEST', str(Path.home() / 'traitscope/manifest/approved')))
OUT = PRIVATE / 'preliminary-c1c2-v1' / 'test'
METHODS = (1, 2)


def roster(db):
    ids = db.ids('test')
    random.Random(42).shuffle(ids)   # a partial run is then a random subsample
    return ids


def config_hash(db):
    files = ['common.py', 'pipeline.py', 'experiment.py', 'gpu.py', 'configs/base.json', 'configs/ipip50.json',
             'prompts/system.txt', 'prompts/v1.txt', 'prompts/D.txt', 'prompts/Q.txt', 'prompts/repair.txt']
    return digest([db.hash, {f: sha(ROOT / f) for f in files}])


def run(shard, shards):
    from gpu import GPU
    db = Benchmark(MANIFEST, DIGEST)
    config = config_hash(db)
    users = db.texts(roster(db)[shard::shards])
    OUT.mkdir(parents=True, exist_ok=True)
    backend = GPU()
    for c in METHODS:   # C1 for the whole shard first: it is about ten times faster
        for j, (uid, segments) in enumerate(users.items(), 1):
            path = OUT / 'rows' / f'C{c}' / (uid + '.json')
            if path.exists():
                assert read(path)['config'] == config, 'configuration changed since earlier rows'
                continue
            call = Session(backend, OUT, 'v1', config, uid)
            start = time.perf_counter()
            try:
                values, unsupported = predict(c, segments, call)
                status = 'ok'
            except (Invalid, RuntimeError):
                values, unsupported, status = dict.fromkeys(T), None, 'invalid'
            save(path, dict(row=dict(user_id=uid, status=status, **values), unsupported=unsupported,
                            seconds=time.perf_counter() - start, config=config, finished=now()))
            print(f'C{c} {j}/{len(users)} {status}', flush=True)


def report():
    db = Benchmark(MANIFEST, DIGEST)
    ids = roster(db)
    labels, train = db.labels('test'), db.labels('train')
    mu = matrix(list(train), train).mean(0)
    rows_out, table = [], {}
    rng = np.random.default_rng(42)
    for name in ('C1', 'C2', 'train_mean'):
        if name == 'train_mean':
            done, logs = ids, []
        else:
            done = [u for u in ids if (OUT / 'rows' / name / (u + '.json')).exists()]
            logs = [read(OUT / 'rows' / name / (u + '.json')) for u in done]
        if len(done) < 10:
            print(f'{name}: only {len(done)} users done, skipped')
            continue
        y = matrix(done, {u: labels[u] for u in done})
        if name == 'train_mean':
            x = np.broadcast_to(mu, y.shape).copy()
            valid = np.ones(y.shape, bool)
        else:
            x = matrix(done, {r['row']['user_id']: r['row'] for r in logs})
            valid = np.isfinite(x)
            x = np.where(valid, x, mu)   # same policy as the pipeline: train mean for failures
        draws = np.vstack([np.arange(len(y)), rng.integers(len(y), size=(CFG['bootstrap'], len(y)))])
        parts = [metrics(y[i], x[i], valid[i]) for i in np.array_split(draws, 21)]
        m = {k: np.vstack([p[k] for p in parts]) for k in parts[0]}
        table[name] = {}
        print(f'\n{name}: n={len(done)}/{len(ids)} coverage={valid.all(1).mean():.3f}')
        print('trait   pearson [95% CI]          mae    pred_sd  truth_sd')
        for j, t in enumerate([*T, 'macro']):
            r = {k: interval(m[k][:, j]) for k in ('pearson', 'spearman', 'mae', 'rmse', 'pred_sd', 'truth_sd')}
            table[name][t] = r
            p = r['pearson']
            ci = 'undefined' if p['value'] is None else f"{p['value']:+.3f} [{p['lower']:+.3f},{p['upper']:+.3f}]"
            print(f"{t:6}  {ci:25} {r['mae']['value']:6.2f} {r['pred_sd']['value']:8.2f} {r['truth_sd']['value']:9.2f}")
            rows_out.extend(dict(method=name, n=len(done), trait=t, metric=k, **v) for k, v in r.items())
        uns = [r['unsupported'] for r in logs if r.get('unsupported')]
        if uns:
            print('unsupported items %:', {t: round(float(np.mean([u[t] for u in uns])), 1) for t in T})
    if not table:
        return
    save(OUT / 'metrics.csv', rows_out)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels_x = [*T, 'macro']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ('pearson', 'mae'), ('Pearson r', 'MAE (0-100)')):
        names = [n for n in table if key == 'mae' or n != 'train_mean']
        for i, n in enumerate(names):
            ax.bar(np.arange(6) + i * 0.8 / len(names), [table[n][t][key]['value'] or 0 for t in labels_x],
                   0.8 / len(names), label=n)
        ax.set_xticks(np.arange(6) + 0.3, labels_x)
        ax.set_title(title)
        ax.axhline(0, color='black', lw=0.6)
        ax.legend()
    fig.suptitle('A1 preliminary (Test): C1 direct vs C2 questionnaire, Qwen3-4B')
    fig.tight_layout()
    fig.savefig(OUT / 'a1_preliminary.png', dpi=200)
    print('\nsaved:', OUT / 'metrics.csv', OUT / 'a1_preliminary.png')


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        report()
