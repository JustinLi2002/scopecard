"""CPU reconstruction of all primary endpoints from count files only.
Run alongside coco_confirm.py, without any model imports or internet connection.
"""
from pathlib import Path
from itertools import combinations
import csv
import numpy as np
from archive import OUT,sha
from coco import MODELS
from coco_confirm import joint, bootstrap

def read(name):
    with (OUT/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f,delimiter='\t'))

def attest(root):
    manifest={r['file']:r['sha256'] for r in read('coco_manifest.tsv')}
    endpoints, r1 = {}, {}
    for m in MODELS:
        path=root/(m+'_ranks.npz')
        if sha(path)!=manifest[path.name]:
            raise ValueError('input integrity error '+m)
        with np.load(path,allow_pickle=False) as f:
            o=np.asarray(f['kept'],dtype=int); u=np.asarray(f['excluded'],dtype=int)
        assert len(o)==len(u)==25000
        r1[m]=np.stack((o==0,o+u==0),axis=1).reshape(5000,5,2).mean(1)
        for size in [0,8]:
            lower=upper=0.
            bins=size//(1+o)
            for g in set(bins):
                # A separate check with Python scalar sorts.
                a=sorted(o[bins==g].tolist())
                b=sorted(u[bins==g].tolist())
                lower+=sum(1./(1+x+y) for x,y in zip(a,reversed(b)))
                upper+=sum(1./(1+x+y) for x,y in zip(a,b))
            endpoints[m,size]=np.array([lower,upper])/len(o)
    X=[]; record=read('coco_identification.tsv')
    totals={0:0,8:0}
    for i,j in combinations(MODELS,2):
        for b in (0,8):
            low,high=endpoints[i,b]-endpoints[j,b][::-1]
            [row]=[v for v in record if v['pair']==i+'-'+j and int(v['B'])==b]
            np.testing.assert_allclose([low,high],[float(row['lower']),float(row['upper'])],atol=1e-12,rtol=0)
            totals[b]+=int(low>1e-12 or high< -1e-12)
        x=r1[i]-r1[j]
        X.append(x[:,0]-x[:,1])
    X=np.array(X).T
    lo,hi,q=joint(X.mean(0),bootstrap(X))
    reference=[r for r in read('coco_joint.tsv') if r['family']=='primary6']
    np.testing.assert_allclose(np.stack([X.mean(0),lo,hi],axis=1),
                [[float(row[k]) for k in ['estimate','low','high']] for row in reference],atol=1e-12,rtol=0)
    print('All six primary intervals match. MRR resolved without bands and with five bands:',totals)

if __name__=='__main__':
    attest(OUT/'coco_counts')
