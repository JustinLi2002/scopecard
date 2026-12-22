"""Post hoc. Send only an O rank bucket and (optionally) its rounding bit.
Drop candidate capacities from the release. Thus bounds remain conservative
relative to an analyst who also knows all per-query capacity restrictions.
"""
from archive import load_wn, dump, WN_MODELS
from bounds import rank, totals
from itertools import combinations
import numpy as np


def bins_required(max_rank, cap, epsilon):
    """Minimum interval count for the worst-case width. See THEORY.md."""
    if max_rank < 1 or cap < 1 or epsilon < 0:
        raise ValueError("Invalid range")
    def f(r):
        return 1/r - 1/(r+cap)
    ranges=[]
    left=1
    while left<=max_rank:
        low,high=left,max_rank
        while low<high:
            mid=(low+high+1)//2
            if f(left)-f(mid)<=2*epsilon:
                low=mid
            else:
                high=mid-1
        ranges.append((left,low))
        left=low+1
    return ranges

def main():
    fits, pairs = [], []
    for m,s,tid,n,nu,a,t,b,u,d in load_wn():
        x,y=2*a+t,2*b+u
        for B in [0,2,4,8,16,32,64]:
            band=B//rank(x)
            for opt in ('bucket','bucket_parity'):
                keys=[band] if opt=='bucket' else [band,x%2]
                sizes=np.unique(np.stack(keys,axis=1),axis=0,return_counts=True)[1]
                lo,hi=totals(x,y,keys,None,parity=len(keys)==2)
                actual=(1/rank(x+y)).mean()
                assert lo-1e-12<=actual<=hi+1e-12
                fits.append(dict(model=m,seed=s,B=B,release=opt,groups=len(sizes),
                                 singletons=int(np.sum(sizes==1)),min_size=min(sizes),
                                 low=lo,high=hi,actual=actual))
    dump('wn_minimal_fits.tsv',fits)
    for B in sorted(set(r['B'] for r in fits)):
        for opt in ('bucket','bucket_parity'):
            for a,b in combinations(WN_MODELS,2):
                for s in ['mean',0,1,2,3,4]:
                    def get(m,stat):
                        return np.mean([r[stat] for r in fits if r['B']==B and r['release']==opt and
                                        r['model']==m and (s=='mean' or r['seed']==s or m=='popularity')])
                    lo,hi=get(a,'low')-get(b,'high'),get(a,'high')-get(b,'low')
                    pairs.append(dict(B=B,release=opt,pair=a+'-'+b,seed=s,learned=int(b!='popularity'),
                                      low=lo,high=hi,actual=get(a,'actual')-get(b,'actual'),
                                      identified=int(lo>1e-12 or hi< -1e-12)))
            subset=[p for p in pairs if p['B']==B and p['release']==opt and p['learned']]
            groups=[r['groups'] for r in fits if r['B']==B and r['release']==opt]
            print(B,opt,min(groups),max(groups),sum(p['identified'] for p in subset if p['seed']=='mean'),
                  sum(p['identified'] for p in subset if p['seed']!='mean'))
    dump('wn_minimal_pairs.tsv',pairs)

if __name__=='__main__':
    main()
