"""Create the bucketed release or verify MRR signs from just its two histograms.
The verify command needs only Python's standard library and the JSON file.
"""
import argparse
from itertools import combinations
import json
from collections import Counter
from pathlib import Path
import math

FILE=Path(__file__).resolve().parent/'results'/'wn_five_bands.json'

def publish(path):
    from archive import load_wn, rank
    payload={}
    for m,s,tid,n,nu,a,t,b,u,d in load_wn():
        x,y=2*a+t,2*b+u
        band=8//rank(x)
        payload.setdefault(m,[]).append({
            str(h):[sorted(Counter(v[band==h].tolist()).items()) for v in (x,y)]
            for h in (0,1,2,4,8)})
    path.write_text(json.dumps(payload,separators=(',',':')),encoding='utf8')

def endpoints(blocks):
    lower=[]; upper=[]
    if set(blocks)!=set('01248'): raise ValueError('unexpected bins')
    for h,blocks_h in blocks.items():
        xx,yy=[sorted(v for v,n in hist for _ in range(n)) for hist in blocks_h]
        if len(xx)!=len(yy) or any(8//(1+(x+1)//2)!=int(h) for x in xx):
            raise ValueError('mismatched bucket')
        lower.extend(1/(1+(x+1)//2+(y+1)//2) for x,y in zip(xx,reversed(yy)))
        upper.extend(2/(2+x+y) for x,y in zip(xx,yy))
    if len(lower)!=6266: raise ValueError('unexpected number of queries')
    return math.fsum(lower)/len(lower),math.fsum(upper)/len(upper)

def verify(path):
    raw=json.loads(path.read_text(encoding='utf8'))
    intervals={m:[endpoints(s) for s in runs] for m,runs in raw.items()}
    learned=sorted(m for m in intervals if m!='popularity')
    if len(learned)!=5 or not all(len(intervals[m])==5 for m in learned):
        raise ValueError('expected 5 models and 5 seeds')
    resolved=seed_total=0
    for i,j in combinations(learned,2):
        diffs=[(x-v,y-u) for (x,y),(u,v) in zip(intervals[i],intervals[j])]
        lo,hi=[math.fsum(z)/5 for z in zip(*diffs)]
        resolved+=int(lo>1e-12 or hi< -1e-12)
        seed_total+=sum(l>1e-12 or h< -1e-12 for l,h in diffs)
        print(i,j,f'[{lo:+.8f}, {hi:+.8f}]')
    print('Resolved means',resolved,'of 10. Resolved same-seed gaps',seed_total,'of 50.')
    return resolved,seed_total

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--publish',action='store_true',help='write the local illustrative histograms')
    p.add_argument('--file',type=Path,default=FILE)
    args=p.parse_args()
    if args.publish: publish(args.file)
    verify(args.file)
