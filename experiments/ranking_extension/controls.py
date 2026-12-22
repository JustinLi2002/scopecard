"""Size controls. Uses fixed test positives and uniform negatives of the O size."""
from itertools import combinations
import json
import numpy as np
from scipy.stats import hypergeom
from archive import (ROOT, GW, OUT, records, load_wn, runs, dump, sha, check_record,
                     WN_MODELS, GW_MODELS, rank)
import gowalla_common as G

MC = 2048
def cdf(N,K,m,j):
    """P(X<=j) for X successes out of m draws among N, with K successes."""
    N,K,m,j = np.broadcast_arrays(N,K,m,j)
    assert np.all((N>=m)&(m>=0)&(K>=0)&(K<=N))
    z = np.where(j>=np.minimum(m,K),1.,0.)
    idx = (j>=np.maximum(0,m+K-N))&(j<np.minimum(m,K))
    if idx.any():
        z[idx] = hypergeom.cdf(j[idx],N[idx],K[idx],m[idx])
    return z

def wn_hit(N,A,T,m,k):
    """P(2X+Y <= 2(k-1)) by conditioning on strict outrankers X."""
    ans = cdf(N,A,m,k-1)
    tie = (T>0)&(A+T>=k)
    n,a,t,b = N[tie],A[tie],T[tie],m[tie]
    vals = np.zeros(len(n))
    for x in range(k):
        sel = (x<=a)&(x<=b)&(b-x<=n-a)
        if not sel.any():
            continue
        nn,aa,tt,bb = [v[sel] for v in (n,a,t,b)]
        vals[sel] += hypergeom.pmf(x,nn,aa,bb)*cdf(nn-aa,tt,bb-x,2*(k-1-x))
    ans[tie]=vals
    assert np.all((ans>=0)&(ans<=1+1e-8))
    return ans

def rr_no_ties(N,A,m):
    miss = cdf(N+1,A+1,m+1,0)
    return (N+1)/((A+1.)*(m+1)) * (1-miss)

def wn_mrr(N,A,T,m,seed,per_query=False):
    j = T>0
    n,a,t,b = (z[j] for z in (N,A,T,m))
    means = np.zeros(len(m))
    means[~j] = rr_no_ties(N[~j],A[~j],m[~j])
    fixed = means.sum()
    rng = np.random.default_rng(seed)
    totals = []
    for _ in range(MC//64):
        x = rng.hypergeometric(a,n-a,b,size=(64,len(n)))
        y = rng.hypergeometric(t,n-a-t,b-x)
        values = 1./rank(2*x+y)
        totals.extend((fixed + values.sum(axis=1))/len(m))
        means[j] += values.sum(axis=0)/MC
    assert abs(means.mean()-np.mean(totals))<1e-12
    if per_query:
        return means
    return np.mean(totals),np.std(totals,ddof=1)/np.sqrt(len(totals))

def point(region, m, s, name, o, c, r, err=0., hi=None):
    return dict(dataset=region,model=m,seed=s,metric=name,O=np.mean(o),C=np.mean(c),
                Rlo=np.mean(r),Rhi=np.mean(r if hi is None else hi),mcse=err)

def wn_controls():
    rows = []
    for i,(m,s,tid,n,nu,a,t,b,u,d) in enumerate(load_wn()):
        N,A,T = n+nu,a+b,t+u
        O,C = rank(2*a+t),rank(2*A+T)
        v = 1-(A+.5*T)/N
        rows.append(point('WN',m,s,'AUC',1-(a+.5*t)/n,v,v))
        for k in (1,10):
            rows.append(point('WN',m,s,'H'+str(k),O<=k,C<=k,wn_hit(N,A,T,n,k)))
        rr,err = wn_mrr(N,A,T,n,[20261220,i])
        rows.append(point('WN',m,s,'MRR',1/O,1/C,rr,err))
    return rows

def pos_order(q,score,key):
    """Zero-based position among test positives only, sorted by score then tie key."""
    perm = np.lexsort((key,-score,q))
    start = np.flatnonzero(np.r_[True,np.diff(q)!=0])
    ret = np.empty(len(q),dtype=np.int64)
    ret[perm]=np.arange(len(q))-start[q]
    return ret

def population():
    import os, pathlib
    root = pathlib.Path(os.environ.get('REPLAY_GW_TARGET', ROOT/'results/gowalla_target'))
    for line in (root/'target_files.sha256').read_text().splitlines():
        digest,path = line.split()
        assert digest==sha(root/path)
    T = G.load_target(root)
    L = T['n_locs']
    loc = T['pair_loc'].astype(np.int64)
    q = T['user_rel'][T['pair_user']].astype(np.int64)
    role = T['pair_role']
    deg = np.bincount(loc[np.isin(role,[G.ROLE_TRAIN,G.ROLE_EXTRA])],minlength=L)
    key = G.tie_key(L)
    order = np.lexsort((key,-deg))
    inv = np.empty_like(order)
    inv[order]=np.arange(L)
    owned = q>=0
    own_keys = np.sort(q[owned]*L+inv[loc[owned]])
    test = role==G.ROLE_TEST
    return (L,key,deg,inv,own_keys,np.sort(q[test]*L+loc[test]),T['files_sha256'])

def gw_controls(store=None):
    L,key,deg,inv,own,positives,target_hash = population()
    table = records('gw')
    rows,files = [],[]
    for m,s in runs(GW_MODELS):
        d = GW/'runs/E2'/f'{m}_s{s}'/'score'
        meta=json.loads((d/'meta.json').read_text())
        assert meta['passed'] and meta['target_files_sha256']==target_hash
        for fn in ['counts.npz','topk.npz']:
            sign = sha(d/fn)
            assert sign==meta['files_sha256'][fn]
            files.append(dict(file=(d/fn).relative_to(ROOT).as_posix(),sha256=sign))
        with np.load(d/'counts.npz',allow_pickle=False) as f:
            q,loc = f['q'].astype(np.int64),f['loc'].astype(np.int64)
            n,a,t = (f['main_'+k].astype(np.int64) for k in ['n','above','ties'])
            score=f['score']
        assert np.array_equal(np.sort(q*L+loc),positives) and len(q)==217242
        counts=np.bincount(q)
        assert len(counts)==29858 and min(counts)>0 and np.all(np.diff(q)>=0)
        def avg(v):
            return np.bincount(q,weights=v)/counts
        N,A,T = n.sum(1),a.sum(1),t.sum(1)
        ao = avg(1-(a[:,0]+t[:,0]/2)/n[:,0])
        ac = avg(1-(A+T/2)/N)
        check_record(table,m,s,'auc_O',ao)
        check_record(table,m,s,'auc_C',ac)
        rows.append(point('GW',m,s,'AUC',ao,ac,ac))
        order = pos_order(q,score,key[loc])
        j = 19-order
        if m=='popularity':
            # Exact number of non-owned places ahead including tie-key precedence.
            assert np.array_equal(deg[loc],score)
            before=np.searchsorted(own,q*L+inv[loc])-np.searchsorted(own,q*L)
            K=inv[loc]-before
            assert np.all((A<=K)&(K<=A+T))
            Klo=Khi=K
        else:
            Klo,Khi=A,A+T
        with np.load(d/'topk.npz',allow_pickle=False) as z:
            ro,rc=z['recall_O'],z['recall_C']
            assert np.array_equal(z['q'],np.arange(len(counts)))
            for tag,vals in [('O',ro),('C',rc)]:
                top=z['top'+tag+'_loc']
                hits=np.isin(z['q'].astype(np.int64)[:,None]*L+top,positives).sum(1)
                np.testing.assert_allclose(vals,hits/counts,atol=1e-12,rtol=0)
                check_record(table,m,s,'recall_'+tag,vals)
        assert np.all((avg(Khi<=j)<=rc+1e-12)&(avg(Klo<=j)>=rc-1e-12))
        assert np.all((avg(a[:,0]+t[:,0]<=j)<=ro+1e-12)&(avg(a[:,0]<=j)>=ro-1e-12))
        # Top-20 membership on C also determines which side of the cutoff a tie lies on.
        hit = order < np.rint(rc[q]*counts[q]).astype(int)
        Klo=np.where(hit,Klo,np.maximum(Klo,j+1))
        Khi=np.where(hit,np.minimum(Khi,j),Khi)
        assert np.all(Klo<=Khi)
        lo=avg(cdf(N,Khi,n[:,0],j))
        hi=avg(cdf(N,Klo,n[:,0],j))
        assert np.all((lo>=rc-1e-10)&(lo<=hi+1e-10))
        rows.append(point('GW',m,s,'R20',ro,rc,lo,hi=hi))
        if store is not None:
            store[m,s] = np.column_stack((ro,rc,lo,hi))
    dump('gw_inputs.tsv',files)
    return rows

def contrasts(rows,models):
    result = []
    for name in sorted(set(r['metric'] for r in rows)):
        def collect(m):
            part=[r for r in rows if r['model']==m and r['metric']==name]
            return np.array([np.mean([r[k] for r in part]) for k in ('O','C','Rlo','Rhi')]+
                            [np.linalg.norm([r['mcse'] for r in part])/len(part)])
        for a,b in combinations(models,2):
            v,w=collect(a),collect(b)
            o,c=v[:2]-w[:2]
            lo,hi=v[2]-w[3],v[3]-w[2]
            assert lo<=hi+1e-11
            result.append(dict(dataset=rows[0]['dataset'],metric=name,pair=a+'-'+b,
                               O=o,C=c,Rlo=lo,Rhi=hi,total=o-c,
                               composition_lo=o-hi,composition_hi=o-lo,
                               size_lo=lo-c,size_hi=hi-c,mcse=np.hypot(v[4],w[4])))
    return result

if __name__=='__main__':
    for func,mods,label in [(gw_controls,GW_MODELS,'gw'),(wn_controls,WN_MODELS,'wn')]:
        rows=func()
        dump(label+'_controls.tsv',rows)
        dump(label+'_contrasts.tsv',contrasts(rows,mods))
        print(label,len(rows),'model records',flush=True)
