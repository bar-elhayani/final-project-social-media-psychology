#!/usr/bin/env python3
"""Step 2: build the group-level experiment inputs (NO LLM is called).

  python3 prepare_groups.py                                  # main experiment (benchmark/configs/opus_group_gender_main_v1.json)
  python3 prepare_groups.py --group-size 5                   # sensitivity run: change ONE parameter
  python3 prepare_groups.py --words-per-user 250 --run-name wpu250

Pipeline: cache (build_cache.py) -> personality-subreddit exclusion -> exact-duplicate removal per user ->
eligibility (>= min_usable_words) -> balanced selection of users WITHOUT using Big Five scores ->
nested random grouping -> complete-comment sampling per user -> shuffled group text -> prompts + private metadata.

Everything is written to data/pandora/group_experiment/ (git-ignored). Prompts never contain scores, gender,
user names or any other metadata; reference scores, membership and gender live in separate private files.
"""
import argparse
import collections
import copy
import datetime
import gzip
import glob
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (INDEPENDENT_PARAMS, TRAITS, abspath, build_username_regex, changed_params, collapse_ws,  # noqa: E402
                    file_sha256, load_config, load_json, load_original_constants, load_personality_subreddits,
                    load_prompt_template, n_words, order_key, render_user_prompt, resolved_params, seed_for,
                    short_hash)

BIG_FIVE = TRAITS


# =============================================================================================== config
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None)
    ap.add_argument('--run-name', default=None)
    ap.add_argument('--overwrite', action='store_true', help='allow replacing an existing run directory')
    ap.add_argument('--allow-multi', action='store_true', help='allow changing more than one parameter at once')
    g = ap.add_argument_group('single-parameter overrides (sensitivity experiments)')
    g.add_argument('--group-size', type=int)
    g.add_argument('--words-per-user', type=int)
    g.add_argument('--total-words', type=int, help='words per group; words_per_user = total / group_size')
    g.add_argument('--sampling', choices=['random', 'chronological'])
    g.add_argument('--text-handling', choices=['complete', 'truncate'])
    g.add_argument('--prompt-variant', choices=['group', 'original'])
    g.add_argument('--presentation', choices=['mixed', 'separated'], help='mixed = comments of all people interleaved; separated = "Person k:" sections')
    g.add_argument('--include-personality-subreddits', action='store_true', help='sensitivity: keep comments from the 41 personality subreddits (same participants and groups)')
    ap.add_argument('--run-root', default=None, help='write the run directory under this root instead of <work_dir>/runs (e.g. /tmp for regression checks)')
    g.add_argument('--seed', type=int, help='master seed (affects selection, grouping and sampling)')
    g.add_argument('--selection-seed', type=int)
    g.add_argument('--grouping-seed', type=int)
    g.add_argument('--sampling-seed', type=int)
    g.add_argument('--users-per-gender', type=int)
    return ap.parse_args()


def apply_overrides(cfg, a):
    cfg = copy.deepcopy(cfg)
    if a.group_size is not None:
        cfg['grouping']['group_size'] = a.group_size
    if a.words_per_user is not None and a.total_words is not None:
        sys.exit('use either --words-per-user or --total-words (total = group_size x words_per_user)')
    if a.words_per_user is not None:
        cfg['sampling']['words_per_user'] = a.words_per_user
    if a.total_words is not None:
        if a.total_words % cfg['grouping']['group_size']:
            sys.exit('--total-words must be divisible by the group size')
        cfg['sampling']['words_per_user'] = a.total_words // cfg['grouping']['group_size']
    if a.sampling:
        cfg['sampling']['method'] = a.sampling
    if a.text_handling:
        cfg['sampling']['text_handling'] = a.text_handling
    if a.prompt_variant:
        cfg['prompt']['variant'] = a.prompt_variant
    if a.presentation:
        cfg['prompt']['presentation'] = a.presentation
    if a.include_personality_subreddits:
        cfg['text_cleaning']['exclude_personality_subreddits'] = False
    if a.seed is not None:
        cfg['seed'] = a.seed
    for comp, v in (('selection', a.selection_seed), ('grouping', a.grouping_seed), ('sampling', a.sampling_seed)):
        if v is not None:
            cfg['seeds'][comp] = v
    if a.users_per_gender is not None:
        cfg['selection']['users_per_gender'] = a.users_per_gender
    return cfg


def default_run_name(changed):
    if not changed:
        return 'main_v1'
    short = {'group_size': 'gs', 'words_per_user': 'wpu', 'total_words': 'tw', 'sampling_method': 'samp',
             'text_handling': 'text', 'prompt_variant': 'prompt', 'seed_selection': 'selseed',
             'seed_grouping': 'grpseed', 'seed_sampling': 'smpseed', 'users_per_gender': 'upg',
             'presentation': 'pres', 'personality_subreddits': 'ps'}
    return '_'.join(f'{short[k]}{v["new"]}' for k, v in changed.items() if k != 'total_words') or 'variant'


# =============================================================================================== data loading
def load_profiles(cfg):
    A = pd.read_csv(abspath(cfg['paths']['profiles']))
    A['full_b5'] = A[BIG_FIVE].notna().all(axis=1)
    return A


def load_cache(cache_dir, ps_set, exclude_ps, raw_path):
    meta = load_json(os.path.join(cache_dir, 'cache_meta.json'))
    if meta['source_size'] != os.stat(raw_path).st_size:
        sys.exit('cache does not match the raw comments file: run build_cache.py --force')
    comments, n_ps, w_ps = collections.defaultdict(list), collections.Counter(), collections.Counter()
    for part in sorted(glob.glob(os.path.join(cache_dir, 'part_*.jsonl.gz'))):
        with gzip.open(part, 'rt', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                a = r['a']
                if exclude_ps and r['s'].lower() in ps_set:
                    n_ps[a] += 1
                    w_ps[a] += r['w']
                    continue
                comments[a].append((r['t'], r['n'], sys.intern(r['s']), r['w'], r['i'], r['x']))
    stats = collections.defaultdict(lambda: [0] * 6)
    for p in sorted(glob.glob(os.path.join(cache_dir, 'part_*.stats.json'))):
        for au, c in load_json(p)['counters'].items():
            for i, v in enumerate(c):
                stats[au][i] += v
    return meta, comments, n_ps, w_ps, stats


def build_pool(items):
    """Chronological order (ties: file order), exact duplicates of the same user removed, EARLIEST copy kept."""
    items.sort(key=lambda c: (c[0], c[1]))
    seen, pool = set(), []
    for c in items:
        if c[5] in seen:
            continue
        seen.add(c[5])
        pool.append(c)
    return pool


# =============================================================================================== selection
def match_quotas(ref_counts, avail, n_total):
    """Quotas per stratum so that the other gender has the SAME stratum distribution as the reference gender
    (capped by availability; shortfall is redistributed proportionally to the reference distribution)."""
    keys = sorted(set(ref_counts) | set(avail))
    quota = {k: min(ref_counts.get(k, 0), avail.get(k, 0)) for k in keys}
    deficit = n_total - sum(quota.values())
    while deficit > 0:
        spare = {k: avail.get(k, 0) - quota[k] for k in keys if avail.get(k, 0) - quota[k] > 0}
        if not spare:
            raise RuntimeError('not enough eligible users to reach the requested sample size')
        w = {k: ref_counts.get(k, 0) for k in spare}
        if sum(w.values()) == 0:
            w = {k: 1 for k in spare}
        tot = sum(w.values())
        raw = {k: deficit * w[k] / tot for k in spare}
        add = {k: min(int(math.floor(raw[k])), spare[k]) for k in spare}
        rem = deficit - sum(add.values())
        for k in sorted(spare, key=lambda k: (-(raw[k] - math.floor(raw[k])), k)):
            if rem == 0:
                break
            if add[k] < spare[k]:
                add[k] += 1
                rem -= 1
        for k in spare:
            quota[k] += add[k]
        deficit = n_total - sum(quota.values())
    return quota


def select_participants(elig, cfg, seed):
    """elig: DataFrame(author, gender, test_name, type). Uses ONLY gender and label-source columns, never scores."""
    n = cfg['selection']['users_per_gender']
    genders = cfg['eligibility']['main_genders']
    cols = cfg['selection']['balance_on']
    elig = elig.copy()
    elig['stratum'] = elig[cols].fillna('unknown').astype(str).agg('|'.join, axis=1)
    pools = {g: sorted(elig.loc[elig.gender == g, 'author']) for g in genders}
    for g in genders:
        if len(pools[g]) < n:
            raise RuntimeError(f'only {len(pools[g])} eligible users with gender {g}, need {n}')
    strat = dict(zip(elig.author, elig.stratum))
    ref_g = min(genders, key=lambda g: (len(pools[g]), g))
    rng_ref = random.Random(f'{seed}-select-{ref_g}')
    ref_users = pools[ref_g] if len(pools[ref_g]) == n else sorted(rng_ref.sample(pools[ref_g], n))
    ref_counts = collections.Counter(strat[u] for u in ref_users)
    chosen = {ref_g: ref_users}
    quotas = {ref_g: dict(ref_counts)}
    for g in genders:
        if g == ref_g:
            continue
        avail = collections.Counter(strat[u] for u in pools[g])
        q = match_quotas(ref_counts, avail, n)
        rng = random.Random(f'{seed}-select-{g}')
        users = []
        for s in sorted(q):
            if q[s]:
                users += rng.sample(sorted(u for u in pools[g] if strat[u] == s), q[s])
        chosen[g] = sorted(users)
        quotas[g] = {k: v for k, v in q.items() if v}
    return chosen, ref_g, quotas, strat


def balance_report(chosen, elig):
    e = elig.set_index('author')
    out = {}
    for col in ('test_name', 'type'):
        tab = {g: collections.Counter(e.loc[us, col].fillna('unknown')) for g, us in chosen.items()}
        keys = sorted(set().union(*[set(t) for t in tab.values()]))
        gs = sorted(chosen)
        tvd = 0.5 * sum(abs(tab[gs[0]].get(k, 0) / len(chosen[gs[0]]) - tab[gs[1]].get(k, 0) / len(chosen[gs[1]]))
                        for k in keys) if len(gs) == 2 else None
        out[col] = {'counts': {k: {g: tab[g].get(k, 0) for g in gs} for k in keys}, 'total_variation_distance': tvd}
    return out


# =============================================================================================== grouping
def make_groups(chosen, group_size, seed):
    """Per gender: ONE seeded shuffle of the users (independent of group size), then consecutive blocks. Groups of
    5, 10 and 20 are therefore nested (a group of 10 = two groups of 5), so sensitivity runs reuse the participants."""
    blocks = []
    for g in sorted(chosen):
        order = sorted(chosen[g])
        random.Random(f'{seed}-grouporder-{g}').shuffle(order)
        if len(order) % group_size:
            raise RuntimeError(f'{len(order)} users of gender {g} cannot be split into groups of {group_size}')
        blocks += [(g, order[i:i + group_size]) for i in range(0, len(order), group_size)]
    random.Random(f'{seed}-groupids-{group_size}').shuffle(blocks)           # ids must not reveal gender or order
    return [{'group_id': f'grp{group_size}_{i + 1:03d}', 'gender': g, 'users': us} for i, (g, us) in enumerate(blocks)]


# =============================================================================================== sampling
def _walk(pool, order, cap, stop_at, ok):
    """Take comments in the given order; a comment that would push the total above `cap` is skipped (never cut);
    stop as soon as the total reaches `stop_at`."""
    chosen, cum, skipped_filter, skipped_long = [], 0, 0, 0
    for idx in order:
        c = pool[idx]
        text = collapse_ws(c[5])
        if not ok(text):
            skipped_filter += 1
            continue
        if cum + c[3] > cap:
            skipped_long += 1
            continue
        chosen.append((c, text, c[3]))
        cum += c[3]
        if cum >= stop_at:
            break
    return chosen, cum, skipped_filter, skipped_long


def pick_comments(pool, order, budget, tol, handling, ok, relaxed_factor):
    """Returns (chosen, words, skipped_by_filters, skipped_too_long, tier).
    truncate (tier 0): strict budget, the last comment is cut at a word boundary.
    complete, tier 1: comments in order; a comment is taken if the total stays <= budget*(1+tol); stop at >= budget.
    complete, tier 2 (only if tier 1 stays below budget*(1-tol), e.g. a user who writes only long comments):
        restart; comments up to budget*relaxed_factor are allowed; stop at >= budget*(1-tol).
    complete, tier 3 (only if still empty): the shortest complete comment that passes the filters.
    A comment is never cut in the complete modes."""
    if handling == 'truncate':
        chosen, cum, sk_f = [], 0, 0
        for idx in order:
            c = pool[idx]
            text = collapse_ws(c[5])
            if not ok(text):
                sk_f += 1
                continue
            take = min(c[3], budget - cum)
            chosen.append((c, text if take == c[3] else ' '.join(text.split()[:take]), take))
            cum += take
            if cum >= budget:
                break
        return chosen, cum, sk_f, 0, 0
    lower = budget * (1 - tol)
    best = _walk(pool, order, budget * (1 + tol), budget, ok)
    tier = 1
    if best[1] < lower:
        alt = _walk(pool, order, budget * relaxed_factor, lower, ok)
        if alt[1] > best[1] and (alt[1] >= lower or best[1] < lower):
            best, tier = alt, 2
    if not best[0]:
        cands = [(pool[i][3], i) for i in order if ok(collapse_ws(pool[i][5]))]
        if cands:
            w, i = min(cands)
            best, tier = ([(pool[i], collapse_ws(pool[i][5]), w)], w, best[2], best[3]), 3
    return best[0], best[1], best[2], best[3], tier


def extend_selection(pool, order, carry, budget, tol, relaxed_factor, ok):
    """Continue a smaller selection to a larger budget WITHOUT dropping anything already selected (nesting).
    carry = (chosen, cum, skipped_filter, skipped_long, tier). New comments are appended in walk order."""
    chosen, cum, _, _, tier = carry
    chosen = list(chosen)
    taken = {c[0][1] for c in chosen}
    hi, lower = budget * (1 + tol), budget * (1 - tol)
    sk_f = sk_l = 0
    for cap, stop, relaxed in ((hi, budget, False), (budget * relaxed_factor, lower, True)):
        if relaxed and cum >= lower:
            break
        for idx in order:
            if cum >= stop:
                break
            c = pool[idx]
            if c[1] in taken:
                continue
            text = collapse_ws(c[5])
            if not ok(text):
                if not relaxed:
                    sk_f += 1
                continue
            if cum + c[3] > cap:
                if not relaxed:
                    sk_l += 1
                continue
            chosen.append((c, text, c[3]))
            taken.add(c[1])
            cum += c[3]
            if relaxed:
                tier = max(tier, 2)
    return chosen, cum, sk_f, sk_l, tier


def pick_nested(pool, order, budget, tol, ok, relaxed_factor, chain):
    """Complete-comment selection for `budget`. Budgets in `chain` (e.g. 100 < 200 < 250 < 500 < 1000) are built
    by extending the previous stage, so the comments of a smaller budget are a subset of the larger one. The first
    stage (and any budget outside the chain, e.g. 50) is built from scratch by pick_comments."""
    if budget not in chain or budget == chain[0]:
        return pick_comments(pool, order, budget, tol, 'complete', ok, relaxed_factor), True
    cur = pick_comments(pool, order, chain[0], tol, 'complete', ok, relaxed_factor)
    for b in chain[1:]:
        cur = extend_selection(pool, order, cur, b, tol, relaxed_factor, ok)
        if b == budget:
            return cur, True
    return cur, True


def truncate_selection(pool, order, sel, budget, ok):
    """Strict-budget variant of an existing complete selection (same underlying comments).
    total > budget: the words beyond the budget are removed from the END of the selection (the last comment is cut at a
    word boundary; if more must go, whole trailing comments are dropped). total < budget: further comments are taken
    from the same walk order (including previously skipped long ones) and the last one is cut to reach the budget.
    Returns (items, info)."""
    items = [(c, text, w) for c, text, w in sel[0]]
    cum = sel[1]
    cut = removed = added = 0
    if cum > budget:
        excess = cum - budget
        while excess > 0:
            c, text, w = items[-1]
            if w <= excess:
                items.pop(); excess -= w; removed += w; cut += 1
            else:
                items[-1] = (c, ' '.join(text.split()[:w - excess]), w - excess); removed += excess; cut += 1; excess = 0
    elif cum < budget:
        taken = {c[1] for c, _, _ in items}
        for idx in order:
            if cum >= budget:
                break
            c = pool[idx]
            if c[1] in taken:
                continue
            text = collapse_ws(c[5])
            if not ok(text):
                continue
            take = min(c[3], budget - cum)
            items.append((c, text if take == c[3] else ' '.join(text.split()[:take]), take))
            taken.add(c[1]); cum += take; added += take
            if take < c[3]:
                cut += 1
    total = sum(w for _, _, w in items)
    return items, {'words_removed': removed, 'words_added': added, 'n_cut_comments': cut, 'words': total}


def user_order(pool, author, method, seed):
    keys = [order_key(seed, author, c[4]) for c in pool]
    if method == 'random':
        return sorted(range(len(pool)), key=lambda i: keys[i])
    return sorted(range(len(pool)), key=lambda i: (pool[i][0], keys[i]))      # chronological: earliest first


# =============================================================================================== main
def main():
    t0 = time.time()
    a = parse_args()
    base_cfg = load_config(a.config)
    cfg = apply_overrides(base_cfg, a)
    changed = changed_params(base_cfg, cfg)
    indep = [k for k in changed if k in INDEPENDENT_PARAMS]
    if 'group_size' in indep and 'words_per_user' in indep and 'total_words' not in changed:
        indep.remove('words_per_user')          # group size varied while the total group text is held fixed = one design change
    if len(indep) > 1 and not a.allow_multi:
        sys.exit(f'more than one parameter differs from the main configuration ({indep}). Change one at a time, '
                 f'or pass --allow-multi if this is intentional.')
    pv = resolved_params(cfg)
    gs, wpu = pv['group_size'], pv['words_per_user']
    run_name = a.run_name or default_run_name(changed)
    work = abspath(cfg['paths']['work_dir'])
    run_dir = os.path.join(a.run_root or os.path.join(work, 'runs'), run_name)
    if os.path.exists(run_dir) and not a.overwrite:
        sys.exit(f'run directory exists: {run_dir} (use --run-name or --overwrite). Nothing was changed.')
    if cfg['prompt']['presentation'] == 'separated' and cfg['prompt']['variant'] == 'original':
        sys.exit('the original (single-person) prompt cannot be combined with the separated presentation')
    os.makedirs(run_dir, exist_ok=True)
    tc, el = cfg['text_cleaning'], cfg['eligibility']
    print(f'run: {run_name} | changed vs main config: {changed or "nothing"}')

    # ---- 1. data
    ps_set, ps_spec = load_personality_subreddits(cfg)
    orig = load_original_constants()
    A = load_profiles(cfg)
    prof = A.set_index('author')
    cache_dir = os.path.join(work, 'cache')
    meta, comments, n_ps, w_ps, stats = load_cache(cache_dir, ps_set, tc['exclude_personality_subreddits'],
                                                   abspath(cfg['paths']['comments']))
    print(f'cache loaded: {sum(len(v) for v in comments.values())} comments, {len(comments)} users '
          f'({time.time() - t0:.0f}s)', flush=True)

    # ---- 2. pools + eligibility (Week 1 rules; the leak regex / user-name filters act later, at sampling time)
    pools, rows = {}, []
    for au, items in comments.items():
        n_before_dedup = len(items)
        words_before_dedup = sum(c[3] for c in items)
        pool = build_pool(items) if tc['dedup_within_user'] else sorted(items, key=lambda c: (c[0], c[1]))
        pools[au] = pool
        rows.append({'author': au, 'gender': prof.at[au, 'gender'], 'test_name': prof.at[au, 'test_name'],
                     'type': prof.at[au, 'type'], 'comments_after_ps': n_before_dedup,
                     'words_after_ps': words_before_dedup, 'comments_usable': len(pool),
                     'words_usable': sum(c[3] for c in pool)})
    E = pd.DataFrame(rows)
    E['eligible'] = E.words_usable >= el['min_usable_words']
    elig = E[E.eligible & E.gender.isin(el['main_genders'])]
    verified = {g: int(((E.gender == g) & E.eligible).sum()) for g in el['main_genders'] + el['cache_extra_genders']}
    ref_counts = cfg['audit_reference']['eligible_users']
    print('eligible users (>= %d usable words): newly verified %s | previous audit %s' % (
        el['min_usable_words'], verified, ref_counts), flush=True)

    # ---- 3. funnel (aggregate counts only, no identities)
    funnel = {}
    for g in ['m', 'f', 't', '(missing)']:
        gm = A['gender'].fillna('(missing)') == g
        a_full = A[gm & A.full_b5]
        names = set(a_full.author)
        desc = set(a_full[a_full['type'].isin(el['exclude_label_types'])].author)
        c = np.sum([stats[x] for x in names], axis=0) if names else np.zeros(6)
        ent = {'users_full_big_five': len(names), 'users_label_type_description': len(desc),
               'raw_comments': int(c[0]), 'english': int(c[1]), 'removed_or_empty': int(c[2]),
               'shorter_than_min_words': int(c[3]), 'kept_after_basic_cleaning': int(c[4])}
        txt = E[E.gender == g]
        if len(txt):
            ent.update({'users_with_text_candidates': len(txt),
                        'comments_after_personality_subreddit_exclusion': int(txt.comments_after_ps.sum()),
                        'comments_after_duplicate_removal': int(txt.comments_usable.sum()),
                        'words_after_personality_subreddit_exclusion': int(txt.words_after_ps.sum()),
                        'words_after_duplicate_removal': int(txt.words_usable.sum()),
                        'users_with_min_usable_words': int(txt.eligible.sum())})
        funnel[g] = ent
    json.dump({'newly_verified_eligible': verified, 'previous_audit': ref_counts, 'by_gender': funnel},
              open(os.path.join(run_dir, 'funnel.json'), 'w'), indent=1)

    # ---- 4. participants (shared by all runs with the same selection settings)
    sel_seed = seed_for(cfg, 'selection')
    btc = base_cfg['text_cleaning']        # participants always follow the BASE cleaning rules (same users in every sensitivity run)
    sel_key = {'eligibility': el, 'cleaning': {k: btc[k] for k in ('language', 'min_words_per_comment',
               'exclude_personality_subreddits', 'dedup_within_user')},
               'selection': cfg['selection'], 'seed': sel_seed, 'ps_sha': file_sha256(abspath(tc['personality_subreddits_file'])),
               'cache_source_size': meta['source_size']}
    sel_id = short_hash(sel_key)
    ppath = os.path.join(work, 'participants', f'participants_{sel_id}.json')
    if os.path.exists(ppath):
        P = load_json(ppath)
        chosen = {g: sorted(u['username'] for u in P['users'] if u['gender'] == g) for g in el['main_genders']}
        print(f'participants reused from {os.path.basename(ppath)}')
    else:
        chosen, ref_g, quotas, strat = select_participants(elig[['author', 'gender', 'test_name', 'type']], cfg, sel_seed)
        users = [{'username': u, 'gender': g, 'test_name': None if pd.isna(prof.at[u, 'test_name']) else prof.at[u, 'test_name'],
                  'type': None if pd.isna(prof.at[u, 'type']) else prof.at[u, 'type']}
                 for g in sorted(chosen) for u in chosen[g]]
        os.makedirs(os.path.dirname(ppath), exist_ok=True)
        P = {'selection_id': sel_id, 'created_utc': datetime.datetime.utcnow().isoformat(timespec='seconds'),
             'selection_key': sel_key, 'reference_gender_for_balancing': ref_g, 'users': users,
             'note': 'PRIVATE: contains user names. Selection used only gender and label source (test_name, type), never Big Five scores.'}
        json.dump(P, open(ppath, 'w'), indent=1)
        print(f'participants selected -> {os.path.basename(ppath)}')
    bal = balance_report(chosen, elig[['author', 'gender', 'test_name', 'type']])
    json.dump({'selection_id': sel_id, 'users_per_gender': {g: len(v) for g, v in chosen.items()},
               'eligible_pool': {g: int((elig.gender == g).sum()) for g in chosen}, 'balance': bal},
              open(os.path.join(run_dir, 'selection_summary.json'), 'w'), indent=1)
    print('source balance (total variation distance m vs f): test_name %.3f | type %.3f' % (
        bal['test_name']['total_variation_distance'], bal['type']['total_variation_distance']))

    # ---- 5. groups
    groups = make_groups(chosen, gs, seed_for(cfg, 'grouping'))
    print(f'groups: {len(groups)} ({collections.Counter(g["gender"] for g in groups)}) of {gs} users')

    # ---- 6. sampling + prompts
    sm = cfg['sampling']
    presentation = cfg['prompt'].get('presentation', 'mixed')
    tkey = 'group_separated' if (presentation == 'separated') else cfg['prompt']['variant']
    tmpl_path = abspath(cfg['prompt']['templates'][tkey])
    system_prompt, user_tmpl = load_prompt_template(tmpl_path)
    leak_re = orig['LEAK'] if tc['apply_original_leak_regex'] else None
    seed_s = seed_for(cfg, 'sampling')
    chain = sm.get('nesting_chain', [])
    clue_re = re.compile(r"(?i)\b(personality|introvert\w*|extrovert\w*|extravert\w*|ambivert\w*|neurotic\w*|myers|briggs|mbti|"
                         r"enneagram|socionic\w*|big five|hsp|highly sensitive|cognitive functions?)\b")
    inputs, private, refs = [], [], []
    clue_counts = collections.Counter()
    for g in groups:
        uname_re = build_username_regex(g['users']) if tc['drop_comments_mentioning_group_usernames'] else None

        def ok(text, leak_re=leak_re, uname_re=uname_re):
            return not (leak_re and leak_re.search(text)) and not (uname_re and uname_re.search(text))

        members, per_user_texts = [], []
        for u in g['users']:
            pool = pools[u]
            order_u = user_order(pool, u, sm['method'], seed_s)
            comp, _ = pick_nested(pool, order_u, wpu, sm['overshoot_tolerance'], ok, sm['relaxed_cap_factor'], chain)
            tr_items, tr_info = truncate_selection(pool, order_u, comp, wpu, ok)
            if sm['text_handling'] == 'truncate':
                sel = tr_items; cum = tr_info['words']
            else:
                sel = comp[0]; cum = comp[1]
            sk_f, sk_l, tier = comp[2], comp[3], comp[4]
            # nesting check against the next smaller budget of the chain / 50-word stage
            nested_in_parent = None
            smaller = [b for b in chain if b < wpu] if wpu in chain else []
            if smaller:
                prev, _ = pick_nested(pool, order_u, smaller[-1], sm['overshoot_tolerance'], ok, sm['relaxed_cap_factor'], chain)
                nested_in_parent = {c[0][1] for c in prev[0]} <= {c[0][1] for c in sel}
            sub_ps = sum(1 for c in sel if c[0][2].lower() in ps_set)
            clues = sum(1 for c in sel if clue_re.search(c[1]))
            clue_counts[(g['gender'], 'comments')] += len(sel)
            clue_counts[(g['gender'], 'from_personality_subreddits')] += sub_ps
            clue_counts[(g['gender'], 'with_personality_terms')] += clues
            members.append({'username': u, 'test_name': None if pd.isna(prof.at[u, 'test_name']) else prof.at[u, 'test_name'],
                            'type': None if pd.isna(prof.at[u, 'type']) else prof.at[u, 'type'],
                            'words': cum, 'n_comments': len(sel), 'comment_ids': [c[0][4] for c in sel], 'tier': tier,
                            'skipped_by_filters': sk_f, 'skipped_too_long': sk_l,
                            'below_tolerance': cum < wpu * (1 - sm['overshoot_tolerance']),
                            'pool_words': sum(c[3] for c in pool),
                            'complete_words': comp[1], 'complete_n_comments': len(comp[0]),
                            'strict_words': tr_info['words'], 'strict_words_removed': tr_info['words_removed'],
                            'strict_words_added': tr_info['words_added'], 'strict_n_cut_comments': tr_info['n_cut_comments'],
                            'nested_in_next_larger_stage': nested_in_parent,
                            'from_personality_subreddits': sub_ps, 'comments_with_personality_terms': clues})
            per_user_texts.append([t for _, t, _ in sel])
        gid = g['group_id']
        if presentation == 'mixed':
            texts = [t for ts in per_user_texts for t in ts]
            random.Random(f'{seed_s}-interleave-{gid}').shuffle(texts)
            block = '\n\n'.join(f'[{i + 1}] {t}' for i, t in enumerate(texts))
        else:
            person_order = list(range(len(per_user_texts)))
            random.Random(f'{seed_s}-personorder-{gid}').shuffle(person_order)
            parts, k = [], 0
            for pi, u_idx in enumerate(person_order):
                parts.append(f'Person {pi + 1}:')
                members[u_idx]['person_number'] = pi + 1
                for t in per_user_texts[u_idx]:
                    k += 1
                    parts.append(f'[{k}] {t}')
            block = '\n\n'.join(parts)
            texts = [t for ts in per_user_texts for t in ts]
        prompt = render_user_prompt(user_tmpl, gs, block)
        ref = {t: float(np.mean([prof.at[u, t] for u in g['users']])) for t in BIG_FIVE}
        gw = sum(m['words'] for m in members)
        inputs.append({'username': gid, 'buckets': [], 'true_scores': {}, 'system': system_prompt, 'prompt': prompt})
        refs.append({'group_id': gid, 'gender': g['gender'], 'n_users': gs, **ref})
        private.append({'group_id': gid, 'gender': g['gender'], 'n_users': gs, 'members': members,
                        'actual_words': gw, 'n_comments': len(texts), 'reference_scores': ref,
                        'prompt_chars': len(system_prompt) + len(prompt), 'approx_tokens': (len(system_prompt) + len(prompt)) // 4,
                        'system': system_prompt, 'prompt': prompt})

    # ---- 7. baselines that do not use evaluation targets: users OUTSIDE the experiment
    part_set = {u for g in chosen.values() for u in g}
    ext = A[A.full_b5 & ~A['type'].isin(el['exclude_label_types']) & ~A.author.isin(part_set)]
    base = {'constant_50': {t: 50.0 for t in BIG_FIVE},
            'external_mean_all': {t: float(ext[t].mean()) for t in BIG_FIVE},
            'external_mean_by_gender': {gg: {t: float(ext[ext.gender == gg][t].mean()) for t in BIG_FIVE} for gg in el['main_genders']},
            'n_external_users': {'all': int(len(ext)), **{gg: int((ext.gender == gg).sum()) for gg in el['main_genders']}},
            'definition': 'constant_50 = the anchor stated in the prompt ("50 = average adult"), fixed a priori. external_mean_* = mean '
                          'Big Five of PANDORA users with complete scores and label type != description who are NOT among the '
                          'experiment participants, so no evaluation target is used.'}

    # ---- 8. write
    out = lambda n: os.path.join(run_dir, n)  # noqa: E731
    with open(out('group_zeroshot_inputs.jsonl'), 'w', encoding='utf-8') as f:
        for r in inputs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(out('groups_private.jsonl'), 'w', encoding='utf-8') as f:
        for r in private:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    json.dump(refs, open(out('group_reference_scores.json'), 'w'), indent=1)
    json.dump(base, open(out('baseline_constants.json'), 'w'), indent=1)
    manifest = {'run_name': run_name, 'created_utc': datetime.datetime.utcnow().isoformat(timespec='seconds'),
                'experiment_id': cfg['experiment_id'], 'config': cfg, 'resolved_parameters': pv,
                'changed_vs_main_config': changed, 'selection_id': sel_id,
                'expected_groups': len(chosen) * (cfg['selection']['users_per_gender'] // gs),
                'prompt_template': tmpl_path, 'prompt_template_sha256': file_sha256(tmpl_path),
                'original_prompt_sha256': file_sha256(abspath(cfg['prompt']['templates']['original'])),
                'personality_subreddits_file': abspath(tc['personality_subreddits_file']),
                'personality_subreddits_sha256': file_sha256(abspath(tc['personality_subreddits_file'])),
                'personality_subreddit_count': len(ps_set),
                'leak_regex_pattern': orig['LEAK'].pattern if leak_re else None,
                'raw_comments_size_bytes': meta['source_size'], 'cache_rows': meta['text_rows'],
                'dedup_rule': 'exact duplicate text (stripped) of the same user; the earliest copy is kept; applied after '
                              'personality-subreddit exclusion',
                'word_count_rule': 'len(text.split())',
                'selection_rule_complete': 'tier 1: comments in random (or chronological) order; a comment is taken if the total '
                                           'stays <= words_per_user*(1+overshoot_tolerance); stop when words_per_user is reached; '
                                           'comments that would overshoot are skipped; comments are never cut. tier 2 (only if tier 1 '
                                           'ends below words_per_user*(1-tolerance)): restart, comments up to words_per_user*'
                                           'relaxed_cap_factor are allowed, stop at words_per_user*(1-tolerance). tier 3 (only if '
                                           'still empty): the shortest complete comment.',
                'presentation': presentation, 'prompt_variant': cfg['prompt']['variant'], 'prompt_template_key': tkey,
                'sampling_strategy': f'{sm["method"]}, seed {seed_s}', 'truncation_rule': sm['text_handling'],
                'nesting_chain': chain, 'group_ids': [g['group_id'] for g in groups],
                'approx_tokens_total': int(sum(r['approx_tokens'] for r in private)),
                'approx_tokens_per_call_median': int(np.median([r['approx_tokens'] for r in private])),
                'actual_words_total': int(sum(r['actual_words'] for r in private)),
                'inputs_sha256': None, 'model': None, 'model_version': None, 'generation_settings': 'set by the runner at execution time (claude -p, tools disabled, no session persistence)',
                'prediction_status': 'not_run', 'llm_called': False,
                'seconds': round(time.time() - t0, 1)}
    manifest['inputs_sha256'] = file_sha256(out('group_zeroshot_inputs.jsonl'))
    json.dump(manifest, open(out('run_manifest.json'), 'w'), indent=1, default=str)
    tot = collections.defaultdict(lambda: collections.Counter())
    for r in private:
        for m in r['members']:
            c = tot[r['gender']]
            c['users'] += 1; c['complete_words'] += m['complete_words']; c['strict_words'] += m['strict_words']
            c['words_removed_by_strict'] += m['strict_words_removed']; c['words_added_by_strict'] += m['strict_words_added']
            c['users_with_cut_comment'] += int(m['strict_n_cut_comments'] > 0); c['cut_comments'] += m['strict_n_cut_comments']
            c['comments_selected'] += m['complete_n_comments']
    json.dump({'by_gender': {g: dict(c) for g, c in tot.items()},
               'note': 'complete = whole comments (total may exceed the budget by up to the tolerance); strict = same comments, the end is cut to the exact budget'},
              open(out('truncation_stats.json'), 'w'), indent=1)
    json.dump({'by_gender_and_kind': {f'{g}|{k}': v for (g, k), v in sorted(clue_counts.items())},
               'note': 'counts only; personality-related words are NOT removed automatically (only the original LEAK regex is applied). comments_with_personality_terms uses a broader word list than the leak regex.'},
              open(out('text_clues.json'), 'w'), indent=1)

    gw = [r['actual_words'] for r in private]
    uw = [m['words'] for r in private for m in r['members']]
    print(f'written {len(inputs)} prompts to {run_dir}')
    print(f'words per group: min {min(gw)} | median {int(np.median(gw))} | max {max(gw)} | target {gs * wpu}')
    print(f'words per user:  min {min(uw)} | median {int(np.median(uw))} | max {max(uw)} | target {wpu}')
    print(f'users below tolerance: {sum(m["below_tolerance"] for r in private for m in r["members"])} | fallback tiers: '
          f'{dict(collections.Counter(m["tier"] for r in private for m in r["members"]))}')
    print(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
