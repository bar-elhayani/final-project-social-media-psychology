"""IPIP transport validation and privacy-safe failure diagnostics."""
import traceback
from common import check, ratings, ITEMS

def canonical(x, ids, last, event):
    wrapped = type(x) is dict
    if wrapped:
        check(set(x) in ({'items'}, {'source','items'}), 'wrapper')
        x = x['items']
    check(type(x) is list and len(x)==len(ids), 'count')
    rows = []
    changes = []
    objects = 0
    for r in x:
        if type(r) is dict:
            check(set(r)=={'item_id','answer','basis'}, 'fields')
            r = [r['item_id'],r['answer'],r['basis']]
            objects += 1
        check(type(r) is list and len(r)==3, 'echo_or_shape')
        i,a,b = r
        check(type(i) is int and type(a) is int and 1<=a<=5, 'id_or_range')
        check(b in ('supported','none'), 'basis')
        if b=='none' and a!=3:
            item = next((v for v in ITEMS if v['id']==i),None)
            check(item is not None,'unknown_id')
            t = item['trait']
            delta = (3-a)*2.5*(-1 if item['reverse'] else 1)*(-1 if t=='ES' else 1)
            changes.append(dict(item=i,original=a,applied=3,trait='N' if t=='ES' else t,
                                delta_points=delta))
            a = 3
        rows.append([i,a,b])
    ratings(rows,ids)
    event.update(wrapped=wrapped,object_rows=objects,conflicts=len(changes))
    if changes and not last:
        raise ValueError('none_conflict')
    event['changes']=changes
    return rows

def diagnostic(exc):
    text=str(exc).lower()
    category=next((label for pattern,label in [
        ('out of memory','OOM'),('oom','OOM'),('device-side assert','device_assert'),
        ('context overflow','context_overflow'),('illegal memory','illegal_memory'),
        ('deterministic','determinism'),('cublas','cublas'),('cuda','cuda'),
        ('shape','shape'),('dtype','dtype')] if pattern in text),type(exc).__name__)
    frames=traceback.extract_tb(exc.__traceback__)
    return dict(error=category,exception=type(exc).__name__,
                frames=[dict(function=f.name,line=f.lineno) for f in frames[-6:]])

def metrics(logs,calls):
    valid=first=strict=changed=items=0
    absolute=[]
    for log in logs:
        if not log['row']['status'].startswith('ok'):
            continue
        valid+=1
        events=[calls[e['key']] for e in log['events']]
        edits=[d for e in events for d in e.get('changes',[])]
        first+=int(not any(e['attempt'] for e in events) and not edits)
        strict+=int(not edits)
        changed+=int(bool(edits))
        items+=len(edits)
        delta={t:sum(d['delta_points'] for d in edits if d['trait']==t) for t in 'OCEAN'}
        absolute.append(delta)
    return dict(first_pass_coverage=first/len(logs),strict_coverage=strict/len(logs),
                protocol_coverage=valid/len(logs),corrected_users=changed,corrected_items=items,
                mean_abs_score_shift={t:sum(abs(r[t]) for r in absolute)/valid if valid else None
                                      for t in 'OCEAN'})
