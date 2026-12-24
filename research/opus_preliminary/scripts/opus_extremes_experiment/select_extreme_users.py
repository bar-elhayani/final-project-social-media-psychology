"""
PANDORA: select 250 extreme users (25 high + 25 low per Big Five trait) and
extract their comments by streaming the huge xlsx. Designed for Google Colab.
"""
import glob, json, os, pickle, random, re, time, zipfile
from multiprocessing import Pool
from lxml import etree
import openpyxl

# ------------------------- CONFIG -------------------------
TEXTS_XLSX   = '/content/pandora_texts.xlsx'          # local copy (fast)
LABELS_GLOB  = '/content/drive/**/pandora_self_report2.xlsx'
PARTS_DIR    = '/content/drive/MyDrive/pandora_parts'  # per-sheet checkpoints
OUT_JSONL    = '/content/drive/MyDrive/pandora_extremes_v2.jsonl'
OUT_CSV      = '/content/drive/MyDrive/pandora_extremes_v2_labels.csv'
SEED         = 42
TRAITS       = ['openness', 'conscientiousness', 'extraversion',
                'agreeableness', 'neuroticism']
PER_SIDE     = 25      # 25 high + 25 low per trait
POOL_PER_SIDE = 100    # candidates per side, to allow skipping users with too little text
MIN_COMMENTS = 20
MIN_CHARS    = 5000
MAX_STORED_COMMENTS = 3000   # per candidate user, while scanning
MAX_CHARS_PER_USER  = 30000  # text sent to the model (~7-8k tokens)
MAX_CHARS_PER_COMMENT = 1500
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
# ----------------------------------------------------------


def load_labels(path):
    wb = openpyxl.load_workbook(path, read_only=True)
    labels = {}
    for r in list(wb.active.iter_rows(values_only=True))[1:]:
        if r[0] is None or not isinstance(r[1], str):
            continue
        labels[r[0]] = json.loads(r[1])
    return labels


def build_buckets(labels):
    """bucket[(trait, 'low'|'high')] = candidate usernames, most extreme first.
    Ties are broken by a seeded shuffle (reproducible)."""
    buckets = {}
    for trait in TRAITS:
        users = sorted(u for u, s in labels.items() if s.get(trait) is not None)
        random.Random(f'{SEED}-{trait}').shuffle(users)
        users.sort(key=lambda u: labels[u][trait])          # stable sort
        buckets[(trait, 'low')] = users[:POOL_PER_SIDE]
        buckets[(trait, 'high')] = users[::-1][:POOL_PER_SIDE]
    return buckets


def _cell_text(c):
    t = c.find(f'{NS}is/{NS}t')
    return t.text if t is not None and t.text else ''


def process_sheet(args):
    sheet, pool = args
    os.makedirs(PARTS_DIR, exist_ok=True)
    part = os.path.join(PARTS_DIR, os.path.basename(sheet) + '.pkl')
    if os.path.exists(part):
        return sheet, 'cached'
    found, n_rows, t0 = {}, 0, time.time()
    with zipfile.ZipFile(TEXTS_XLSX) as z, z.open(sheet) as f:
        for _, row in etree.iterparse(f, tag=f'{NS}row'):
            n_rows += 1
            cells = list(row)
            if len(cells) >= 2:
                user = _cell_text(cells[0])
                if user in pool:
                    lst = found.setdefault(user, [])
                    if len(lst) < MAX_STORED_COMMENTS:
                        lst.append(_cell_text(cells[1]))
            row.clear()
            while row.getprevious() is not None:
                del row.getparent()[0]
    with open(part, 'wb') as g:
        pickle.dump(found, g)
    return sheet, f'{n_rows} rows, {len(found)} candidates, {round(time.time()-t0)}s'


def scan_all(pool, workers=2):
    with zipfile.ZipFile(TEXTS_XLSX) as z:
        sheets = sorted((n for n in z.namelist()
                         if n.startswith('xl/worksheets/sheet') and n.endswith('.xml')),
                        key=lambda n: int(re.findall(r'(\d+)\.xml', n)[0]))
    with Pool(workers) as p:
        for sheet, info in p.imap_unordered(process_sheet, [(s, pool) for s in sheets]):
            print(sheet, info, flush=True)


def finalize(labels, buckets):
    """v2: a user may be extreme in several traits. Each of the 10 buckets gets its
    true 25 most extreme users (ties broken by seeded shuffle) among users that pass
    the minimum-text rule. One output row per unique user, with a 'buckets' list."""
    texts = {}
    for part in glob.glob(os.path.join(PARTS_DIR, '*.pkl')):
        with open(part, 'rb') as g:
            for u, lst in pickle.load(g).items():
                texts.setdefault(u, []).extend(lst)
    members, skipped, shortfall = {}, {}, {}
    for trait in TRAITS:
        for side in ('low', 'high'):
            key = f'{trait}_{side}'
            got = 0
            for u in buckets[(trait, side)]:
                if got == PER_SIDE:
                    break
                lst = texts.get(u, [])
                if len(lst) < MIN_COMMENTS or sum(map(len, lst)) < MIN_CHARS:
                    skipped.setdefault(key, []).append(u)
                    continue
                members.setdefault(u, []).append(key)
                got += 1
            if got < PER_SIDE:
                shortfall[key] = got
    rows = []
    for u, bks in members.items():
        rng = random.Random(f'{SEED}-{u}')
        order = texts[u][:]
        rng.shuffle(order)
        picked, total = [], 0
        for t in order:
            t = t[:MAX_CHARS_PER_COMMENT]
            if total + len(t) > MAX_CHARS_PER_USER:
                break
            picked.append(t)
            total += len(t)
        rows.append({'username': u, 'buckets': bks, 'true_scores': labels[u],
                     'n_comments_scanned': len(texts[u]), 'texts': picked})
    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(OUT_CSV, 'w', encoding='utf-8') as f:
        f.write('username,buckets,' + ','.join(TRAITS) + '\n')
        for r in rows:
            f.write(','.join([r['username'].replace(',', ' '), '|'.join(r['buckets'])] +
                             [str(r['true_scores'][t]) for t in TRAITS]) + '\n')
    slots = sum(len(r['buckets']) for r in rows)
    print('unique users:', len(rows), '| bucket slots filled:', slots,
          '| buckets short of 25:', shortfall or 'none')
    print('candidates skipped for too little text (per bucket):',
          {k: len(v) for k, v in skipped.items()} or 'none')
    return rows


def main():
    labels_path = glob.glob(LABELS_GLOB, recursive=True)[0]
    labels = load_labels(labels_path)
    buckets = build_buckets(labels)
    pool = set(u for b in buckets.values() for u in b)
    print('labeled users:', len(labels), '| candidate pool:', len(pool))
    scan_all(pool)
    return finalize(labels, buckets)


if __name__ == '__main__':
    main()
