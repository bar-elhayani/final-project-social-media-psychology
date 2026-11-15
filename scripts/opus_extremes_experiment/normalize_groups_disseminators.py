"""Clean the Colab export of the disseminators groups.

The xlsx files escape "_" as "_x005F_" and line breaks as "_x000D_"; z-scores arrive as strings.
Usage: python3 normalize_groups_disseminators.py <disseminators_groups_400.jsonl> <disseminators_groups_clean.jsonl>
"""
import json, re, sys

def unescape(s):
    s = s.replace('_x005F_', '\x00')                       # literal underscore marker
    s = re.sub(r'_x([0-9A-Fa-f]{4})_', lambda m: ' ' if m.group(1) in ('000D', '000A', '0009') else chr(int(m.group(1), 16)), s)
    return s.replace('\x00', '_')

n = 0
with open(sys.argv[1], encoding='utf-8') as f, open(sys.argv[2], 'w', encoding='utf-8') as o:
    for line in f:
        r = json.loads(line)
        r['username'] = unescape(r['username'])
        r['true_scores'] = {k: float(v) for k, v in r['true_scores'].items()}
        r['texts'] = [re.sub(r'\s+', ' ', unescape(t)).strip() for t in r['texts']]
        o.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('groups written:', n)
