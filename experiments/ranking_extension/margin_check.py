"""Post hoc MRR checks using *only* separate frequency lists, Python >=3.10.

Rows may be permuted independently by band, model and fit. WN counts include
ties in half steps. Outer endpoints certify. Concrete matchings refute.
"""
from pathlib import Path
from statistics import mean
from itertools import combinations
from collections import Counter
import argparse
import json
import math

ROOT = Path(__file__).resolve().parent / 'results'
EPS = 1e-12
LEVELS = (0, 2, 4, 8, 16, 32, 64)
NAMES = {'wn': ('complex','conve','distmult','rescal','transe'),
         'coco': ('clip','openclip','siglip2','qwen')}


def rank(x, ties):
    return 1 + ((x+1)//2 if ties else x)


def expand(hist, limit, cap):
    n = 0
    values = {}
    for value, mult in hist:
        if type(value) is not int or type(mult) is not int or value in values:
            raise ValueError('frequencies require distinct integer keys and integer counts')
        n += mult
        if not 0 <= value <= cap or mult <= 0 or n > limit:
            raise ValueError('frequency out of range')
        values[value] = mult
    return sorted(Counter(values).elements())


def fit(groups, ties):
    """Return retained MRR, enclosing bounds, and two attainable scores."""
    n=0
    totals=[[] for _ in range(5)]
    for x,y in groups:
        if len(x)!=len(y):
            raise ValueError('unequal histogram mass')
        n+=len(x)
        r=[rank(v,ties) for v in x]
        same=math.fsum(1/rank(a+b,ties) for a,b in zip(x,y))
        opposite=math.fsum(1/rank(a+b,ties) for a,b in zip(x,reversed(y)))
        if ties:
            low=math.fsum(1/(a+rank(b,True)-1) for a,b in zip(r,reversed(y)))
            high=math.fsum(2/(2+a+b) for a,b in zip(x,y))
        else:
            low,high=opposite,same
        values=(math.fsum(1/a for a in r),low,high,min(same,opposite),max(same,opposite))
        for col,v in zip(totals,values):
            col.append(v)
    if not n:
        raise ValueError('empty fit')
    return tuple(math.fsum(col)/n for col in totals)


def read_fit(blocks, name, source, key):
    """Pool nested bands without ever joining their two frequency lists."""
    if key not in LEVELS or (key and source%key):
        raise ValueError('requested groups must be coarsenings')
    if set(blocks)!={str(source//r) for r in range(1,source+2)}:
        raise ValueError('missing or unexpected band')
    ties = name=='wn'
    count,capx,capy = (6266,2*41105,2*71094) if ties else (25000,999,4000)
    groups={}
    for h,(left,right) in blocks.items():
        x=expand(left,count,capx)
        y=expand(right,count,capy)
        if len(x)!=len(y) or any(source//rank(v,ties)!=int(h) for v in x):
            raise ValueError('band mismatch')
        dest=0 if key==0 else int(h)//(source//key)
        xx,yy=groups.setdefault(dest,([],[]))
        xx.extend(x)
        yy.extend(y)
    if sum(len(x) for x,_ in groups.values())!=count:
        raise ValueError('wrong total mass')
    for x,y in groups.values():
        x.sort()
        y.sort()
    return fit(groups.values(),ties)


def threshold(lo,hi,tau):
    """Strict comparison. Within 1e-12 of equality we abstain."""
    if lo > tau + EPS:
        return 'above'
    if hi < tau - EPS:
        return 'below'
    return 'open'


def compare(a,b):
    """Orient the comparison toward the retained leader. Handle ties explicitly."""
    if abs(a[0]-b[0])<=EPS:
        raise ValueError('retained scores tie, no unique orientation')
    sign=1 if a[0]>b[0] else -1
    p,q=(a,b) if sign==1 else (b,a)
    d=p[0]-q[0]
    low,high=p[1]-q[2],p[2]-q[1]
    # These two endpoints can be achieved by explicit within-group permutations.
    small,large=p[3]-q[4],p[4]-q[3]
    if not low-EPS<=small<=large<=high+EPS:
        raise ValueError('witness outside bound')
    order=threshold(low,high,0.)
    change=threshold(low,high,d)
    return dict(sign=sign,retained=d,low=low,high=high,witness_lo=small,witness_hi=large,
                order=order,change=change,
                preserved=int(order=='above'),
                direction=int(order=='above' and change!='open'),
                both=int(EPS<small<d-EPS and large>d+EPS))


def records(scores,name,key):
    avgs={m:[tuple(map(mean,zip(*scores[m])))] for m in NAMES[name]}
    for seed,vals in [('mean',avgs)]+([(str(i),scores) for i in range(5)] if name=='wn' else []):
        k=0 if seed=='mean' else int(seed)
        for a,b in combinations(NAMES[name],2):
            yield dict(dataset=name,B=key,pair=a+'-'+b,seed=seed,**compare(vals[a][k],vals[b][k]))


def analyse(raw,name,source,key):
    if set(raw)-({'popularity'} if name=='wn' else set()) != set(NAMES[name]):
        raise ValueError('unexpected models')
    scores={}
    for model in NAMES[name]:
        copies=raw[model] if name=='wn' else [raw[model]]
        if len(copies)!=(5 if name=='wn' else 1):
            raise ValueError('unexpected fits')
        scores[model]=[read_fit(h,name,source,key) for h in copies]
    return list(records(scores,name,key))


def check_strata(raw,primary,variant):
    """Verify that collapsing richer groups gives the original five bands."""
    scores={m:[] for m in NAMES['wn']}
    for m in scores:
        if len(raw[m])!=5:
            raise ValueError('expected five separate fits')
        for i,groups in enumerate(raw[m]):
            collected={h:(Counter(),Counter()) for h in primary[m][i]}
            lists=[]
            for key,xx,yy in groups:
                h,n,u,*extra=key
                if len(extra)!=(0 if variant=='capacities' else 2):
                    raise ValueError('invalid stratum')
                x=expand(xx,6266,2*n)
                y=expand(yy,6266,2*u)
                if not x or len(x)!=len(y) or any(8//rank(v,True)!=h for v in x):
                    raise ValueError('wrong stratum membership')
                collected[str(h)][0].update(x)
                collected[str(h)][1].update(y)
                lists.append((x,y))
            for h,counters in collected.items():
                for counter,ref in zip(counters,primary[m][i][h]):
                    if counter!=Counter(dict(ref)):
                        raise ValueError('strata do not match five-band report')
            scores[m].append(fit(lists,True))
    return list(records(scores,'wn',8))


def report(rows,tau=None,verbose=False):
    rows=[r for r in rows if r['seed']=='mean']
    if verbose:
        for r in rows:
            decision='' if tau is None else '  threshold: '+threshold(r['low'],r['high'],tau)
            leader=r['pair'].split('-')[0 if r['sign']==1 else 1]
            print(f"{r['pair']:23} leader {leader:10} retained {r['retained']:.7f} bounds [{r['low']:.7f}, {r['high']:.7f}] "
                  f"attained [{r['witness_lo']:.7f}, {r['witness_hi']:.7f}]"+decision)
    p,d,b=(sum(r[col] for r in rows) for col in ('preserved','direction','both'))
    n=len(rows)
    print(f"{rows[0]['dataset']} B={rows[0]['B']}  preserved {p}/{n}, direction {d}/{n}, witnesses on both sides {b}/{n}")


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--all',action='store_true',help='Use the separate finer histograms to check every resolution')
    cli.add_argument('--tau',type=float,help='Optional minimum full-set MRR lead, in MRR units')
    cli.add_argument('--strata',action='store_true',help='Recheck WN18RR preserving region sizes and optional side and relation')
    args=cli.parse_args()
    if args.tau is not None and not (0 <= args.tau <= 1):
        cli.error('tau must be in [0,1]')
    for name in NAMES:
        if args.strata:
            if name=='wn':
                primary=json.loads((ROOT/'wn_five_bands.json').read_bytes())
                for variant in ('capacities','relation_side_caps'):
                    raw=json.loads((ROOT/('wn_'+variant+'.json')).read_bytes())
                    print(variant)
                    report(check_strata(raw,primary,variant),args.tau,True)
        elif args.all:
            raw=json.loads((ROOT/(name+'_sixteen_bands.json')).read_bytes())
            primary=json.loads((ROOT/(name+'_five_bands.json')).read_bytes())
            if analyse(raw,name,64,8)!=analyse(primary,name,8,8):
                raise ValueError('coarsened summary differs from five-band check')
            for key in LEVELS:
                report(analyse(raw,name,64,key),args.tau,args.tau is not None)
        else:
            raw=json.loads((ROOT/(name+'_five_bands.json')).read_bytes())
            report(analyse(raw,name,8,8),args.tau,True)
