"""Select the extreme GROUPS from the disseminators (fake/true news) data and collect their tweets.

Run in Google Colab with the shared drive mounted. Nothing is downloaded to a personal computer.
Output: /content/disseminators_groups.jsonl, one line per unique group:
  {"username": <group id>, "buckets": ["Openness_high", ...], "true_scores": {trait: z},
   "group_type": "TRUE"|"FAKE", "texts": [tweets...]}
"username" is the group id so that build_zero_shot_prompts.py and run_opus_cli.py work unchanged.
Notes:
  * The "true" score of a group is score_z, an output of a zero-shot NLI model (distilbert-mnli) on the
    group's pooled tweets. It is NOT a human questionnaire score.
  * A group can be extreme in several traits (one line, several buckets), like PANDORA v2.
"""
import json, random, re, collections
from openpyxl import load_workbook

BASE = ("/content/drive/Shareddrives/פרויקט שנה ד - פרופילים פסיכולוגים/data/"
        "FND TND CLEAN AND PROCESSED/")
SEL = BASE + "disseminators_extreme_selections.xlsx"
TXT = BASE + "disseminators_texts.xlsx"
OUT = "/content/disseminators_groups.jsonl"
PER_SIDE = 25          # upper bound; the file has 20 per side per trait
SEED = 42
MAX_TWEETS_PER_GROUP = 3000

TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]
Z_COLS = {"openness": "Openness to Experience_z", "conscientiousness": "Conscientiousness_z",
          "extraversion": "Extraversion_z", "agreeableness": "Agreeableness_z",
          "neuroticism": "Neuroticism_z"}

# ---- 1. selections -------------------------------------------------------------------------
wb = load_workbook(SEL, read_only=True)
print("sheets:", wb.sheetnames)
ws = wb[wb.sheetnames[0]]
it = ws.iter_rows(values_only=True)
hdr = [str(h).replace("_x005F_", "_") for h in next(it)]   # xlsx escapes "_" as "_x005F_"
print("columns:", hdr)
ix = {h: i for i, h in enumerate(hdr)}
rows = [dict(zip(hdr, r)) for r in it if r and r[0] is not None]
print("rows:", len(rows), "| population values:", collections.Counter(r["population"] for r in rows))
rows = [r for r in rows if r["population"] == "all"]   # also available: "fnd" and "tnd" subsets (200 groups each)

groups = {}
slots = collections.Counter()
for r in rows:
    if int(r["rank"]) > PER_SIDE:
        continue
    gid = r["dataset"]
    bucket = f'{r["trait"]}_{r["direction"]}'
    g = groups.setdefault(gid, {"buckets": [], "type": r["group_type"], "users": r["users"].split(";"),
                                "z": {k: r[c] for k, c in Z_COLS.items()}})
    g["buckets"].append(bucket)
    slots[bucket] += 1
print("bucket slots:", dict(slots))
print("unique groups:", len(groups), "| groups in >1 bucket:", sum(len(g["buckets"]) > 1 for g in groups.values()))
print("group types:", collections.Counter(g["type"] for g in groups.values()))
print("users per group (min/max):", min(len(g["users"]) for g in groups.values()),
      max(len(g["users"]) for g in groups.values()))

# ---- 2. tweets of the needed users ---------------------------------------------------------
need = {u for g in groups.values() for u in g["users"]}
print("distinct users needed:", len(need))
wb2 = load_workbook(TXT, read_only=True)
ws2 = wb2["Texts"]
by_user = collections.defaultdict(list)
n = 0
for i, r in enumerate(ws2.iter_rows(values_only=True)):
    if i == 0:
        continue
    n += 1
    if r[0] in need and r[1]:
        by_user[r[0]].append(str(r[1]))
print("tweet rows scanned:", n, "| users with tweets:", len(by_user), "of", len(need))

# ---- 3. one line per group -----------------------------------------------------------------
rng = random.Random(SEED)
with open(OUT, "w", encoding="utf-8") as f:
    for gid, g in sorted(groups.items()):
        pool = [t for u in g["users"] for t in by_user.get(u, [])]
        rng.shuffle(pool)
        pool = pool[:MAX_TWEETS_PER_GROUP]
        f.write(json.dumps({"username": gid, "buckets": g["buckets"], "group_type": g["type"],
                            "true_scores": g["z"], "n_users_with_text": sum(u in by_user for u in g["users"]),
                            "texts": pool}, ensure_ascii=False) + "\n")
print("written:", OUT)
