"""Provisional boundary based on the planning document. No sampling or cleaning."""
from common import *

FILES=['manifest.csv','labels.csv','texts.jsonl','audit.json']
def index(rows):
    result={r['user_id']:r for r in rows}
    check(len(rows)==len(result)>0,'duplicate or empty user set')
    return result

class Benchmark:
    def __init__(self,path,approved):
        self.path=path
        hashes={name:sha(path/name) for name in FILES}
        check(hashes==read(path/'checksums.json') and digest(hashes)==approved,'unapproved checksum')
        self.hash=approved
        a=read(path/'audit.json')
        self.version=a['version']
        check(a['traits']==list(T) and a['N']=='Neuroticism' and a['scale']==[0,100])
        check(a['split_seed']==a['sampling_seed']==42 and a['excluded_subreddits']==41)
        for k in 'english complete_comments order_preserved no_replacement leak_regex dedup_within dedup_across_before_sampling eligible_1000 exclude_description no_age_gender_filter'.split():
            check(a[k] is True,k)
        self.rows=index(table(path/'manifest.csv'))
        for uid,r in self.rows.items():
            check(re.fullmatch('[0-9a-f]{16}',uid) and r['label_type'].lower()!='description')
            check(r['split'] in ('train','validation','test') and 900<=int(r['n_words'])<=1100)
        for s,p in zip(['train','validation','test'],[.7,.15,.15]):
            check(abs(len(self.ids(s))-len(self.rows)*p)<=1,'split proportion')
    def ids(self,split):
        return [i for i,r in self.rows.items() if r['split']==split]
    def texts(self,ids):
        wanted=set(ids)
        out={}
        seen=set()
        users=set()
        with (self.path/'texts.jsonl').open(encoding='utf8') as f:
            for line in f:
                # Require ID first so sealed records are skipped before JSON decoding.
                m=re.match(r'^\s*\{\s*"user_id"\s*:\s*"([0-9a-f]{16})"',line)
                check(m and m[1] not in users,'text identity')
                uid=m[1]
                users.add(uid)
                if uid not in wanted:
                    continue
                x=parse(line)
                seg=x['comments']
                r=self.rows[uid]
                check(type(seg)==list and len(seg)==int(r['n_comments']))
                check(hashlib.sha256('\n'.join(seg).encode()).hexdigest()==r['text_sha256'],'text checksum')
                check(sum(len(s.split()) for s in seg)==int(r['n_words']))
                for s in seg:
                    check(len(s.split())>=5 and s.strip().lower() not in ('[deleted]','[removed]'))
                    h=digest(' '.join(s.split()))
                    check(h not in seen,'duplicate comment')
                    seen.add(h)
                out[uid]=seg
        check(users==set(self.rows) and set(out)==wanted)
        return out
    def labels(self,split):
        wanted=set(self.ids(split))
        result={}
        seen=set()
        with (self.path/'labels.csv').open(encoding='utf-8-sig') as f:
            header=next(csv.reader([next(f)]))
            check(header[0]=='user_id' and set(T)<=set(header))
            for line in f:
                uid=line.partition(',')[0].strip('"')
                check(uid not in seen)
                seen.add(uid)
                if uid in wanted:
                    row=dict(zip(header,next(csv.reader([line])),strict=True))
                    result[uid]=scores({t:float(row[t]) for t in T})
        check(seen==set(self.rows) and set(result)==wanted)
        return result
