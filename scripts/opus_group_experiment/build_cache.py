#!/usr/bin/env python3
"""Step 1: one streaming pass over data/pandora/all_comments_since_2015.csv (READ-ONLY on the raw file).

For the users that can matter (complete Big Five scores, gender m/f/t, label type != description) it stores the
comments that pass the first, user-independent cleaning rules of the Week 1 protocol: English, not
[deleted]/[removed]/empty, at least 5 words. Rules that depend on later choices (personality subreddits,
duplicates, leak regex, user names) are NOT applied here, so they can change without rescanning 5.6 GB.
For all 1,568 users with complete Big Five scores it also stores per-stage comment counts (for the funnel report).

Output (git-ignored): data/pandora/group_experiment/cache/part_XXX.jsonl.gz, part_XXX.stats.json, cache_meta.json
The scan is split into parts and resumable: if --time-budget stops it, run the same command again.

  python3 build_cache.py [--config ...] [--time-budget 150]
"""
import argparse
import gzip
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRAITS, abspath, load_config  # noqa: E402

CHUNK_SIZE = 250_000
CACHE_VERSION = 1


def author_sets(profiles_path, cfg):
    A = pd.read_csv(profiles_path)
    full = A[TRAITS].notna().all(axis=1)
    genders = cfg['eligibility']['main_genders'] + cfg['eligibility']['cache_extra_genders']
    keep_type = ~A['type'].isin(cfg['eligibility']['exclude_label_types'])      # NaN type is kept, as in the audit
    stats = set(A.loc[full, 'author'])
    text = set(A.loc[full & A['gender'].isin(genders) & keep_type, 'author'])
    return stats, text


def process_chunk(ch, stats_set, text_set, min_words, lang):
    """Returns (per-author counters, list of json lines)."""
    m = ch[ch['author'].isin(stats_set)]
    counters, lines = {}, []
    if m.empty:
        return counters, lines

    def add(series, idx):
        for a, n in series.items():
            counters.setdefault(a, [0, 0, 0, 0, 0, 0])[idx] += int(n)

    add(m.groupby('author').size(), 0)                                  # raw rows
    en = m[m['lang'] == lang]
    add(en.groupby('author').size(), 1)                                 # english rows
    stripped = en['body'].fillna('').str.strip()
    gone = stripped.isin(['[deleted]', '[removed]']) | (stripped == '')
    add(en[gone].groupby('author').size(), 2)                           # deleted / removed / empty
    rest = en[~gone].copy()
    rest['x'] = stripped[~gone]
    rest['w'] = rest['x'].str.split().str.len()
    short = rest['w'] < min_words
    add(rest[short].groupby('author').size(), 3)                        # too short
    kept = rest[~short]
    add(kept.groupby('author').size(), 4)                               # kept comments
    for a, n in kept.groupby('author')['w'].sum().items():
        counters.setdefault(a, [0, 0, 0, 0, 0, 0])[5] += int(n)         # kept words
    k = kept[kept['author'].isin(text_set)]
    if len(k):
        ts = pd.to_numeric(k['created_utc'], errors='coerce').fillna(0)
        for n, a, t, s, w, i, x in zip(k.index, k['author'], ts, k['subreddit'].fillna(''), k['w'], k['id'], k['x']):
            lines.append(json.dumps({'a': a, 'n': int(n), 't': int(t), 's': s, 'w': int(w), 'i': i, 'x': x},
                                    ensure_ascii=False))
    return counters, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--chunks-per-part', type=int, default=12)
    ap.add_argument('--time-budget', type=float, default=0, help='seconds; 0 = no limit')
    ap.add_argument('--force', action='store_true', help='rebuild even if a complete cache exists')
    a = ap.parse_args()
    cfg = load_config(a.config)
    raw = abspath(cfg['paths']['comments'])
    cache_dir = os.path.join(abspath(cfg['paths']['work_dir']), 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, 'cache_meta.json')
    st = os.stat(raw)
    if os.path.exists(meta_path) and not a.force:
        meta = json.load(open(meta_path))
        if meta.get('source_size') == st.st_size and meta.get('version') == CACHE_VERSION:
            print('cache already complete:', meta['n_parts'], 'parts,', meta['text_rows'], 'comment rows')
            return 0
    stats_set, text_set = author_sets(abspath(cfg['paths']['profiles']), cfg)
    print(f'authors with complete Big Five: {len(stats_set)} | authors whose text is cached: {len(text_set)}', flush=True)
    tc = cfg['text_cleaning']
    t0 = time.time()
    reader = pd.read_csv(raw, usecols=['author', 'body', 'created_utc', 'subreddit', 'lang', 'id'],
                         chunksize=CHUNK_SIZE, dtype=str)
    part, cur_counters, cur_lines, cur_chunks, total_rows, text_rows = 0, {}, [], 0, 0, 0
    complete_parts = []

    def part_paths(k):
        return (os.path.join(cache_dir, f'part_{k:03d}.jsonl.gz'), os.path.join(cache_dir, f'part_{k:03d}.stats.json'))

    def flush(k):
        gz, js = part_paths(k)
        with gzip.open(gz + '.tmp', 'wt', encoding='utf-8', compresslevel=3) as f:
            f.write('\n'.join(cur_lines) + ('\n' if cur_lines else ''))
        json.dump({'rows': cur_rows, 'text_rows': len(cur_lines), 'counters': cur_counters}, open(js + '.tmp', 'w'))
        os.replace(gz + '.tmp', gz)
        os.replace(js + '.tmp', js)

    cur_rows = 0
    for ci, ch in enumerate(reader):
        k = ci // a.chunks_per_part
        total_rows += len(ch)
        if all(os.path.exists(p) for p in part_paths(k)):
            if k not in complete_parts:
                complete_parts.append(k)
            continue
        if k != part:
            part, cur_counters, cur_lines, cur_rows = k, {}, [], 0
        counters, lines = process_chunk(ch, stats_set, text_set, tc['min_words_per_comment'], tc['language'])
        for au, c in counters.items():
            tot = cur_counters.setdefault(au, [0] * 6)
            for i2, v in enumerate(c):
                tot[i2] += v
        cur_lines.extend(lines)
        cur_rows += len(ch)
        if ci % a.chunks_per_part == a.chunks_per_part - 1:
            flush(k)
            complete_parts.append(k)
            print(f'part {k} done ({time.time() - t0:.0f}s)', flush=True)
        if a.time_budget and time.time() - t0 > a.time_budget:
            print('time budget reached: progress saved up to the last finished part. Run the same command again.')
            return 3
    # last (possibly partial) part
    k_last = (ci) // a.chunks_per_part
    if not all(os.path.exists(p) for p in part_paths(k_last)):
        flush(k_last)
        complete_parts.append(k_last)
        print(f'part {k_last} done ({time.time() - t0:.0f}s)', flush=True)
    parts = sorted(set(complete_parts))
    text_rows = sum(json.load(open(part_paths(k)[1]))['text_rows'] for k in parts)
    json.dump({'version': CACHE_VERSION, 'source_size': st.st_size, 'source_mtime': st.st_mtime,
               'rows_total': total_rows, 'n_parts': len(parts), 'chunk_size': CHUNK_SIZE,
               'chunks_per_part': a.chunks_per_part, 'n_stats_authors': len(stats_set),
               'n_text_authors': len(text_set), 'text_rows': text_rows,
               'min_words_per_comment': tc['min_words_per_comment'], 'language': tc['language'],
               'cached_genders': cfg['eligibility']['main_genders'] + cfg['eligibility']['cache_extra_genders'],
               'excluded_label_types': cfg['eligibility']['exclude_label_types']},
              open(meta_path, 'w'), indent=1)
    print(f'cache complete: {len(parts)} parts, {total_rows} raw rows scanned, {text_rows} comment rows cached, '
          f'{time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
