"""Locked COCO endpoints, using the cached counts from coco.py report."""
from itertools import combinations
from pathlib import Path
import json, hashlib, csv
import numpy as np
from coco import ROOT, MODELS, load, save, require, sha, verify
from archive import dump, OUT
from controls import rr_no_ties, cdf

def bootstrap(data,draws=2000):
    rng=np.random.default_rng(20261220)
    # Identical row indices across all columns and with the exploratory analysis.
    return np.concatenate([data[rng.integers(len(data),size=(min(50,draws-i),len(data)))].mean(1)
                           for i in range(0,draws,50)])

def joint(est,boot):
    sd=boot.std(0,ddof=1)
    active=(np.ptp(boot,axis=0)>1e-14)&(sd>0)
    z=np.zeros_like(boot)
    z[:,active]=(boot[:,active]-est[active])/sd[active]
    factor=np.quantile(np.max(np.abs(z),axis=1),.95,method='higher')
    margin=np.where(active,factor*sd,0.)
    return est-margin,est+margin,float(factor)

def verify_inputs(root):
    for name in [*MODELS,'text','images']:
        verify(root,name)
    index=load(root/'index.json')
    assert [v['fold'] for v in index]==[i//1000 for i in range(5000)]
    assert len(set(v['id'] for v in index))==5000
    assert np.all(np.diff([v['imgid'] for v in index])>0)
    paths=[root/'index.json',root/'text.json',root/'images.json']
    for m in MODELS:
        info=load(root/(m+'_run.json'))
        assert sha(root/(m+'.npz'))==info['embeddings']
        assert sha(root/(m+'.json'))==info['model_manifest']
        assert sha(root/'index.json')==info['index']
        paths.extend(root/(m+x) for x in ['.json','_run.json','_ranks.npz'])
    dump('coco_manifest.tsv',[dict(file=p.name,sha256=sha(p)) for p in paths])

def recalc(x,y,B):
    # Independent check on histogram bounds without query joins, one image target per text.
    bins=B//(x+1)
    below=above=0.
    for g in np.unique(bins):
        i=np.sort(x[bins==g])
        j=np.sort(y[bins==g])
        below+=(1./(1+i+j[::-1])).sum()
        above+=(1./(1+i+j)).sum()
    return below/len(x),above/len(x)

def run(root=ROOT,replay=False):
    if not replay: verify_inputs(root)
    contrast=load(root/'contrasts.json')
    intervals=load(root/'bounds.json')
    stats,links,rows,roc,origin=[],[],[],{},{}
    for key in MODELS:
        with np.load(root/(key+'_ranks.npz'),allow_pickle=False) as f:
            x,y=f['kept'],f['excluded']
        assert x.shape==y.shape==(25000,) and x.min()>=0 and y.min()>=0 and x.max()<=999 and y.max()<=4000
        n=4999*np.ones_like(x)
        m=999*np.ones_like(x)
        r=x+y
        evals={'AUC':(1-x/999,1-r/4999,1-r/4999),
               'MRR':(1/(1+x),1/(1+r),rr_no_ties(n,r,m))}
        for k in [1,5,10]:
            evals[f'R{k}']=((x<k).astype(float),(r<k).astype(float),cdf(n,r,m,k-1))
        for label,(o,c,p) in evals.items():
            assert np.all(o>=c) if label!='AUC' else True
            stats.append(dict(model=key,metric=label,fixed=o.mean(),full=c.mean(),uniform=p.mean()))
            origin[key,label]=np.array([o.mean(),c.mean(),p.mean()])
        roc[key]=np.column_stack(evals['R1'][:2]).reshape(5000,5,2).mean(1)
        for b in [0,2,4,8,16,32,64]:
            z=recalc(x,y,b)
            [q]=[d for d in intervals if d['model']==key and d['B']==b]
            np.testing.assert_allclose(z,[q['low'],q['high']],atol=1e-12,rtol=0)
            assert z[0]-1e-12<=origin[key,'MRR'][1]<=z[1]+1e-12
    dump('coco_scores.tsv',stats)
    keys=[]; blocks=[]
    for i,j in combinations(MODELS,2):
        name=i+'-'+j
        part=[v for v in contrast if v['pair']==name]
        for metric in evals:
            o,c,r=origin[i,metric]-origin[j,metric]
            matches=[v for v in part if v['metric']==metric]
            assert [v['quantity'] for v in matches]==['fixed','full','uniform','total','composition','size']
            np.testing.assert_allclose([v['mean'] for v in matches],[o,c,r,o-c,o-r,r-c],atol=1e-12,rtol=0)
        actual=origin[i,'MRR'][1]-origin[j,'MRR'][1]
        for b in [0,2,4,8,16,32,64]:
            a,w=([v for v in intervals if v['model']==m and v['B']==b][0] for m in (i,j))
            lo,hi=a['low']-w['high'],a['high']-w['low']
            assert lo-1e-12<=actual<=hi+1e-12
            links.append(dict(pair=name,B=b,lower=lo,upper=hi,width=hi-lo,observed=actual,
                              resolved=int(lo>1e-12 or hi< -1e-12)))
        o,c=(roc[i]-roc[j]).T
        keys.extend((name,q) for q in ['fixed','full','total'])
        blocks.extend((o,c,o-c))
    dump('coco_identification.tsv',links)
    data=np.stack(blocks,axis=1)
    est=data.mean(0)
    rep=bootstrap(data)
    for family,ix in [('primary6',np.arange(2,len(keys),3)),('joint18',np.arange(len(keys)))]:
        lo,hi,critical=joint(est[ix],rep[:,ix])
        for k,col in enumerate(ix):
            pair,q=keys[col]
            [record]=[r for r in contrast if (r['pair'],r['metric'],r['quantity'])==(pair,'R1',q)]
            np.testing.assert_allclose(np.quantile(rep[:,col],[.025,.975]),
                                       [record['low'],record['high']],rtol=0,atol=1e-11)
            rows.append(dict(family=family,pair=pair,quantity=q,estimate=est[col],low=lo[k],
                             high=hi[k],critical=critical,resolved=int(lo[k]>0 or hi[k]<0)))
    dump('coco_joint.tsv',rows)
    dump('coco_all.tsv',contrast)
    for r in stats:
        if r['metric'] in ('R1','MRR'):print(r['model'],r['metric'],*(round(r[f],6) for f in ('fixed','full','uniform')))
    for b in [0,2,4,8,16,32,64]:print('B',b,'resolved',sum(v['resolved'] for v in links if v['B']==b))
    print('Primary Recall@1 simultaneous changes',sum(z['resolved'] for z in rows if z['family']=='primary6'))
if __name__=='__main__':run()
