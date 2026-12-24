"""Private persistent synthetic preflight. No benchmark or labels required."""
from common import Path, os, save
from gpu import GPU
from experiment import execute
import tempfile

def cases():
    samples = {'short':['I plan my week in a notebook every Sunday.',
        'During holidays I sometimes abandon my schedule and improvise.',
        'I took my neighbor shopping when she broke her leg.',
        'I enjoy trying unfamiliar recipes and hosting large dinners.'],
        'sparse':['The library closes early on public holidays.',
                  'The replacement bus leaves from the west entrance.']}
    topics='baking cycling swimming camping drawing gardening astronomy climbing knitting chess sailing pottery photography running reading woodworking music hiking dancing cooking fishing writing'.split()
    leads=['I planned a whole weekend around {} and then cancelled it.',
           'My neighbor says {} is relaxing, but I have my doubts.',
           'For me the best part of {} was meeting the others.',
           'I took up {} to spend some time entirely on my own.']
    details=['I checked the dates twice and packed a spare bag before dinner.',
             'When the rain came we changed plans and made it up as we went.',
             'I worried all night about being late and arrived an hour early.',
             'I lent a stranger my spare jacket and offered to walk back together.',
             'Someone said "I love crowds" but that was the organizer speaking.',
             'The event page listed the address twice and the map was outdated.']
    for k,label in enumerate(['mixed','conflicting','quoted']):
        rows=[]
        for j,topic in enumerate(topics):
            lead=leads[(j+k)%4].format(topic)
            a=details[(j+2*k)%6]
            b=details[(j+2*k+1)%6]
            rows.append(' '.join([lead,a,b]+([['I left shortly after lunch.', 'The door was still locked when we arrived.', 'We waited for my friends and walked home together after sunset.'][k]])))
        samples[label]=rows
    return samples

if __name__=='__main__':
    os.umask(0o077)
    root=Path(os.environ['A1_PRIVATE']).resolve()
    root.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='fiction-',dir=root))
    print(out,{k:len(' '.join(v).split()) for k,v in cases().items()})
    _,summary=execute(cases(),out,GPU(),'v1','fiction-v2','synthetic')
    print(summary)
