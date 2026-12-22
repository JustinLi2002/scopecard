"""Post hoc paired check for the two manuscript pairs, conditional on fitted seeds.
Cross-check every reference expectation against the archived control run."""
import csv
from itertools import combinations
import numpy as np
from controls import wn_mrr, gw_controls, load_wn, rank, dump, OUT


def ci(unit_rows,tag,pair,metric,seed):
    # Columns O, C and expected uniform (lower and upper if ties are unresolved)
    o,c,rl,rh=unit_rows.T
    lower=np.column_stack([o,c,rl,o-c,o-rh,rl-c])
    upper=np.column_stack([o,c,rh,o-c,o-rl,rh-c])
    rng=np.random.default_rng(seed)
    lo=[]; hi=[]
    for _ in range(80):
        ix=rng.integers(len(o),size=(25,len(o)))
        lo.extend(lower[ix].mean(1))
        hi.extend(upper[ix].mean(1))
    for j,name in enumerate(['fixed','full','random','total','composition','size']):
        yield dict(dataset=tag,pair=pair,metric=metric,contrast=name,
                   estimate_lo=lower[:,j].mean(),estimate_hi=upper[:,j].mean(),
                   bootstrap_lo=np.quantile(np.array(lo)[:,j],.025),
                   bootstrap_hi=np.quantile(np.array(hi)[:,j],.975),clusters=len(o))


def check(table,key,a,b):
    with (OUT/(table+'_contrasts.tsv')).open() as f:
        [r]=[r for r in csv.DictReader(f,delimiter='\t') if r['metric']==key and r['pair']==a+'-'+b]
    return np.array([float(r[k]) for k in ('O','C','Rlo','Rhi')])


def main():
    store={}

    def delta(a,b):
        def arr(m): return np.mean([store[m,s] for s in range(5)],axis=0)
        return arr(a)-arr(b)[:,[0,1,3,2]]
    with np.load(OUT/'gw_pair.npz',allow_pickle=False) as z:
        x=z['lgcn2_minus_lgcn3']
        assert x.shape==(29858,4) and np.isfinite(x).all()
    np.testing.assert_allclose(x.mean(0),check('gw','R20','lgcn2','lgcn3'),rtol=0,atol=1e-11)
    rows=list(ci(x,'GW','lgcn2-lgcn3','R20',20261221))
    store={}
    for i,(m,s,tids,n,nu,a,t,b,u,d) in enumerate(load_wn()):
        if m not in ('conve','distmult'): continue
        rr=wn_mrr(n+nu,a+b,t+u,n,[20261220,i],per_query=True)
        store[m,s]=np.column_stack((1/rank(2*a+t),1/rank(2*(a+b)+t+u),rr,rr))
    y=delta('conve','distmult')
    np.testing.assert_allclose(y.mean(0),check('wn','MRR','conve','distmult'),rtol=0,atol=1e-11)
    _,inv,cnt=np.unique(tids,return_inverse=True,return_counts=True)
    assert np.all(cnt==2)
    y=y[np.argsort(inv)].reshape(-1,2,4).mean(1)
    rows+=list(ci(y,'WN','conve-distmult','MRR',20261222))
    dump('paired_checks.tsv',rows)
    for r in rows:
        print(r['dataset'],r['contrast'],*(round(r[k],7) for k in ['estimate_lo','estimate_hi','bootstrap_lo','bootstrap_hi']))

if __name__=='__main__':
    main()
