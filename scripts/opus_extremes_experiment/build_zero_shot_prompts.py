"""Build protocol-style zero-shot inputs (~1,000 words/user) for the Opus experiment.

Usage: python3 build_zero_shot_prompts.py <pandora_extremes_v2.jsonl> <zeroshot_inputs.jsonl>
"""
import json, re, sys, random

IN  = sys.argv[1]
OUT = sys.argv[2]
TARGET_WORDS = 1000
TYPES = 'entj|entp|enfj|enfp|estj|estp|esfj|esfp|intj|intp|infj|infp|istj|istp|isfj|isfp'
LEAK = re.compile(r'(?i)\b(big ?(five|5)|openness|conscientiousness|extraversion|extroversion|'
                  r'agreeableness|neuroticism|personality (test|score)s?|mbti|myers.briggs|'
                  r'16personalities|enneagram|(%s)s?)\b|_MENTION' % TYPES)

SYSTEM = ("You are an expert in personality psychology. You estimate Big Five personality "
          "traits from a person's writing.")
USER = """Below are Reddit comments written by one anonymous person. Based only on their writing, estimate their Big Five personality traits.

Trait definitions:
- openness: openness to experience (curiosity, imagination, interest in new ideas and experiences)
- conscientiousness: organization, responsibility, self-discipline, carefulness
- extraversion: sociability, assertiveness, energy in social situations
- agreeableness: cooperation, kindness, trust and consideration toward others
- neuroticism: tendency toward negative emotion, anxiety and emotional instability

Give each trait a score from 0 to 100 (50 = average adult; higher = more of the trait).

Reply with ONLY a valid JSON object, no other text:
{{"openness": <0-100>, "conscientiousness": <0-100>, "extraversion": <0-100>, "agreeableness": <0-100>, "neuroticism": <0-100>}}

Comments:
{comments}"""

def words(t): return len(t.split())

rows = [json.loads(l) for l in open(IN, encoding='utf-8')]
stats = dict(users=0, dropped_short=0, dropped_removed=0, dropped_dup=0, dropped_leak=0, kept_comments=0)
out, short_users = [], []
for r in rows:
    seen, clean = set(), []
    for t in r['texts']:
        s = t.strip()
        if s in ('[deleted]', '[removed]', ''): stats['dropped_removed'] += 1; continue
        if words(s) < 5: stats['dropped_short'] += 1; continue
        if s in seen: stats['dropped_dup'] += 1; continue
        seen.add(s)
        if LEAK.search(s): stats['dropped_leak'] += 1; continue
        clean.append(s)
    picked, total = [], 0           # texts are already in a seeded random order
    for s in clean:
        if total >= TARGET_WORDS: break
        picked.append(s); total += words(s)
    stats['users'] += 1; stats['kept_comments'] += len(picked)
    if total < TARGET_WORDS: short_users.append((r['username'], total))
    comments = '\n\n'.join(f'[{i+1}] {s}' for i, s in enumerate(picked))
    out.append({'username': r['username'], 'buckets': r['buckets'], 'true_scores': r['true_scores'],
                'n_words': total, 'n_comments': len(picked),
                'system': SYSTEM, 'prompt': USER.format(comments=comments)})
with open(OUT, 'w', encoding='utf-8') as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + '\n')
ws = sorted(o['n_words'] for o in out)
print(stats)
print('words/user min/median/max:', ws[0], ws[len(ws)//2], ws[-1])
print('users below 1000 words after cleaning:', len(short_users), short_users[:10])
chars = sum(len(o['prompt']) + len(o['system']) for o in out)
print('prompt chars total', chars, '~tokens (chars/4):', chars // 4)
