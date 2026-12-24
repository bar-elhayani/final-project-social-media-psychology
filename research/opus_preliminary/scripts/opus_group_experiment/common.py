#!/usr/bin/env python3
"""Shared helpers for the group-level Opus experiment (PANDORA users grouped by gender).

The original experiment (scripts/opus_extremes_experiment/) is only READ here: its text-cleaning regex and
prompt text are loaded from build_zero_shot_prompts.py with `ast`, so they are reused verbatim, never copied.
"""
import ast
import copy
import hashlib
import json
import os
import re

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
ORIGINAL_BUILD = os.path.join(ROOT, 'scripts', 'opus_extremes_experiment', 'build_zero_shot_prompts.py')
DEFAULT_CONFIG = os.path.join(ROOT, 'benchmark', 'configs', 'opus_group_gender_main_v1.json')


def abspath(p):
    """Project-relative paths in configs -> absolute paths."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_config(path=None):
    return load_json(path or DEFAULT_CONFIG)


def seed_for(cfg, component):
    s = cfg.get('seeds', {}).get(component)
    return cfg['seed'] if s is None else s


def n_words(text):
    return len(text.split())


def collapse_ws(text):
    return ' '.join(text.split())


def short_hash(obj, n=10):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()[:n]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def order_key(seed, author, comment_id):
    """Deterministic pseudo-random sort key of one comment. A user's random order depends only on the sampling
    seed, the user and the comment id, so different runs reuse exactly the same underlying order."""
    h = hashlib.blake2b(f'{seed}|{author}|{comment_id}'.encode('utf-8'), digest_size=8).digest()
    return int.from_bytes(h, 'big')


# ---------------------------------------------------------------- original experiment pieces (read only)
def load_original_constants():
    """TARGET_WORDS, TYPES, LEAK, SYSTEM, USER exactly as defined in the original build script."""
    tree = ast.parse(open(ORIGINAL_BUILD, encoding='utf-8').read())
    wanted = {'TARGET_WORDS', 'TYPES', 'LEAK', 'SYSTEM', 'USER'}
    ns = {'re': re}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in wanted):
            exec(compile(ast.Module([node], type_ignores=[]), ORIGINAL_BUILD, 'exec'), ns)
    return {k: ns[k] for k in wanted}


def load_personality_subreddits(cfg):
    spec = load_json(abspath(cfg['text_cleaning']['personality_subreddits_file']))
    names = spec['subreddits']
    assert len(names) == spec['expected_count'], 'personality subreddit list has the wrong length'
    return {s.lower() for s in names}, spec


# ---------------------------------------------------------------- prompts
def load_prompt_template(path):
    text = open(path, encoding='utf-8').read()
    ms, mu = '=== SYSTEM ===', '=== USER ==='
    i, j = text.index(ms), text.index(mu)
    return text[i + len(ms):j].strip(), text[j + len(mu):].strip('\n')


def render_user_prompt(user_template, group_size, comments_block):
    # {comments} is replaced last so that text inside comments can never be re-interpreted as a placeholder.
    return user_template.replace('{group_size}', str(group_size)).replace('{comments}', comments_block)


def build_username_regex(names):
    """Case-insensitive regex that finds any of the given user names.
    >= 6 characters: plain substring match (also inside longer tokens, the strictest reading of "no user names in the text");
    4-5 characters: whole-token match only (a plain substring would hit ordinary words);
    < 4 characters: only in the form u/name."""
    parts = []
    for n in names:
        n = (n or '').strip()
        if not n:
            continue
        esc = re.escape(n)
        if len(n) >= 6:
            parts.append(esc)
        elif len(n) >= 4:
            parts.append(r'(?<![A-Za-z0-9_])' + esc + r'(?![A-Za-z0-9_])')
        else:
            parts.append(r'(?<![A-Za-z0-9_])/?u/' + esc + r'(?![A-Za-z0-9_])')
    return re.compile('|'.join(parts), re.I) if parts else None


# ---------------------------------------------------------------- config overrides (one parameter at a time)
INDEPENDENT_PARAMS = ['group_size', 'words_per_user', 'sampling_method', 'text_handling', 'prompt_variant', 'presentation',
                      'personality_subreddits',
                      'seed_selection', 'seed_grouping', 'seed_sampling', 'users_per_gender']


def resolved_params(cfg):
    return {'group_size': cfg['grouping']['group_size'],
            'words_per_user': cfg['sampling']['words_per_user'],
            'total_words': cfg['grouping']['group_size'] * cfg['sampling']['words_per_user'],
            'sampling_method': cfg['sampling']['method'],
            'text_handling': cfg['sampling']['text_handling'],
            'prompt_variant': cfg['prompt']['variant'],
            'presentation': cfg['prompt'].get('presentation', 'mixed'),
            'personality_subreddits': 'excluded' if cfg['text_cleaning']['exclude_personality_subreddits'] else 'included',
            'seed_selection': seed_for(cfg, 'selection'),
            'seed_grouping': seed_for(cfg, 'grouping'),
            'seed_sampling': seed_for(cfg, 'sampling'),
            'users_per_gender': cfg['selection']['users_per_gender']}


def changed_params(base_cfg, new_cfg):
    a, b = resolved_params(base_cfg), resolved_params(new_cfg)
    return {k: {'base': a[k], 'new': b[k]} for k in a if a[k] != b[k]}


# ---------------------------------------------------------------- reading the comment block back from a prompt
COMMENTS_MARKER = '\nComments:\n'


def parse_prompt_block(prompt):
    """Return (comments, persons): comments = list of (number, text) in prompt order; persons = list of lists of
    comment numbers for the 'Person k:' layout (empty for the mixed layout). Comments never contain a newline
    (whitespace is collapsed at preparation time), so every paragraph is exactly one comment or one header."""
    block = prompt.split(COMMENTS_MARKER, 1)[1]
    comments, persons = [], []
    for para in block.split('\n\n'):
        m = re.match(r'\[(\d+)\] (.*)\Z', para, re.S)
        if m:
            comments.append((int(m.group(1)), m.group(2)))
            if persons:
                persons[-1].append(int(m.group(1)))
        elif re.fullmatch(r'Person \d+:', para):
            persons.append([])
        else:
            raise ValueError('unrecognised paragraph in the comments block: ' + para[:40])
    return comments, persons
