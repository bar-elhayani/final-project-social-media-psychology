"""Rebuild the bundled key from an independently downloaded official HTML file."""
import hashlib, html, json, re, sys
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
parts = raw.decode().split('<span class="domain-label">')[1:]
items = []
for part, trait, factor in zip(parts, ['E','A','C','ES','O'],
        ['Extraversion','Agreeableness','Conscientiousness','Emotional Stability','Intellect'], strict=True):
    title, body = part.split('</span>',1)
    assert factor in title and '10-item scale' in body.split('</table>')[0]
    groups = re.findall(r'<tbody class="keyed-(positive|negative)">(.*?)</tbody>',body.split('</table>')[0],re.S)
    assert [k for k,_ in groups]==['positive','negative']
    for key, group in groups:
        for text in re.findall('<td class="item-text">(.*?)</td>',group):
            items.append(dict(id=len(items)+1,trait=trait,reverse=key=='negative',text=html.unescape(text)))
    print(trait,sum(i['trait']==trait and not i['reverse'] for i in items))
    assert sum(i['trait']==trait for i in items)==10
assert len(set(i['text'] for i in items))==50
print(hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest())
out=dict(source='https://ipip.ori.org/newBigFive5broadKey.htm',version=1,
         html_sha256=hashlib.sha256(raw).hexdigest(),items=items)
Path('configs/ipip50.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
