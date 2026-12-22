"""Replay the original and corrected fixed-minus-full R@1 changes from counts."""
import csv
from itertools import combinations
from pathlib import Path
import numpy as np
from coco_confirm import bootstrap, joint
from coco import MODELS


def run(out):
    def read(path):
        with np.load(path, allow_pickle=False) as x:
            a,b=x['kept'],x['excluded']
            assert a.shape==b.shape==(25000,) and min(a.min(),b.min())>=0
            return np.column_stack((a==0,a+b==0)).reshape(5000,5,2).mean(1)
    current={m:read(out/'coco_counts'/(m+'_ranks.npz')) for m in MODELS}
    old=dict(current,siglip2=read(out/'original_siglip2.npz'))
    pairs=list(combinations(MODELS,2))
    results=[]
    for tag,d in [('original',old),('lowercase',current)]:
        x=np.array([d[i]-d[j] for i,j in pairs])
        y=(x[:,:,0]-x[:,:,1]).T
        est=y.mean(0)
        lo,hi,critical=joint(est,bootstrap(y))
        for k,(i,j) in enumerate(pairs):
            results.append(dict(run=tag,pair=i+'-'+j,sig_fixed=d['siglip2'][:,0].mean(),
                         sig_full=d['siglip2'][:,1].mean(),estimate=est[k],low=lo[k],high=hi[k],
                         critical=critical,resolved=int(lo[k]>0 or hi[k]<0)))
    with (out/'coco_joint.tsv').open(encoding='utf8',newline='') as f:
        rows=[r for r in csv.DictReader(f,delimiter='\t') if r['family']=='primary6']
    assert len(rows)==6
    for a,b,c in zip(results[:6],results[6:],rows):
        assert a['pair']==b['pair']==c['pair']
        if 'siglip2' not in a['pair']: assert a['estimate']==b['estimate']
        for k in ('estimate','low','high','critical','resolved'):
            assert abs(b[k]-float(c[k]))<1e-12
    with (out/'case_sensitivity.tsv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(results)
    print('Replayed both caption pipelines, six paired changes each.')


if __name__=='__main__':
    run(Path(__file__).resolve().parent/'results')
