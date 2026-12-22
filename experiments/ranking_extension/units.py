"""Export and validate the unit-level inputs for the offline replay."""
import csv
import gzip
import numpy as np


def reduced_wn(iterable):
    rows = {}
    for model, seed, tid, n, nu, a, t, b, u, folder in iterable:
        label = model + '_' + str(seed)
        if not rows:
            with gzip.open(folder/'queries.tsv.gz','rt',encoding='utf8') as f:
                meta = sorted(csv.DictReader(f, delimiter='\t'), key=lambda r:r['query_id'])
            assert tid.tolist() == [r['triple_id'] for r in meta]
            rows['block'] = np.unique(tid, return_inverse=True)[1].astype('int32')
            rows['side'] = np.array([r['side'] for r in meta])
            rows['relation'] = np.array([r['relation'] for r in meta])
            rows['size'] = np.stack([n, nu]).astype('int32')
        assert np.array_equal(np.unique(tid, return_inverse=True)[1], rows['block'])
        assert np.array_equal(rows['size'], np.stack([n, nu]))
        counts = np.stack([a,t,b,u])
        rows[label] = counts.astype('int32')
        assert np.array_equal(counts, rows[label])
    assert len(rows) == 30
    return rows


def reduced_gw(controls):
    store = {}
    controls.gw_controls(store)
    def avg(model):
        return np.mean([store[model,s] for s in range(5)],axis=0)
    gap = avg('lgcn2') - avg('lgcn3')[:,[0,1,3,2]]
    assert gap.shape == (29858,4) and np.isfinite(gap).all()
    return gap


def from_rows(archive):
    with np.load(archive.OUT/'wn_units.npz',allow_pickle=False) as data:
        block = data['block']
        n,nu = data['size'].astype('int64')
        assert block.shape == (6266,) and np.all(np.bincount(block)==2)
        assert np.all(n>0) and np.all(nu>0)
        for model,seed in archive.runs(archive.WN_MODELS):
            a,t,b,u=data[model+'_'+str(seed)].astype('int64')
            assert all(np.all(v>=0) for v in [a,t,b,u])
            assert np.all(a+t<=n) and np.all(b+u<=nu)
            yield model,seed,block,n,nu,a,t,b,u,archive.WN/(model+'_s'+str(seed))/'score_bench_test'


def strata(path):
    with np.load(path, allow_pickle=False) as z:
        return z['side'].tolist(), z['relation'].tolist()
