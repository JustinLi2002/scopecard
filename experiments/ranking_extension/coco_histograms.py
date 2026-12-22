"""Verify full-gallery MRR gap ranges from marginal histograms alone.

Default mode uses only the standard library and the JSON. The optional local
build and comparison steps require the study's count archive and tables.
"""
import argparse
import csv
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'results'
HIST = OUT / 'coco_five_bands.json'
MODELS = ('clip', 'openclip', 'siglip2', 'qwen')
BANDS = ('0','1','2','4','8')


def build():
    import numpy as np
    payload = {}
    for model in MODELS:
        with np.load(OUT / 'coco_counts' / (model + '_ranks.npz'), allow_pickle=False) as f:
            x, y = (f[k].astype(int) for k in ('kept', 'excluded'))
        band = 8 // (1+x)
        payload[model] = {h: [sorted(Counter(z[band == int(h)].tolist()).items()) for z in (x,y)]
                          for h in BANDS}
    HIST.write_text(json.dumps(payload,separators=(',',':')), encoding='utf-8')


def expand(pairs, cap):
    counts = Counter()
    for key, n in pairs:
        if (type(key) is not int or not 0 <= key <= cap or type(n) is not int
                or not 1 <= n <= 25000 or key in counts):
            raise ValueError('Invalid count or multiplicity')
        counts[key] = n
    if counts.total() > 25000:
        raise ValueError('Too many rows')
    return sorted(counts.elements())


def endpoints(blocks, group):
    if set(blocks) != set(BANDS):
        raise ValueError('Invalid grouping')
    sizes = 0
    retained, added = [], []
    low, high = [], []
    for h in BANDS:
        u, v = blocks[h]
        x, y = expand(u, 999), expand(v, 4000)
        sizes += len(x)
        if len(x) != len(y) or any(8//(1+a) != int(h) for a in x):
            raise ValueError('Inconsistent marginals')
        retained.extend(x)
        added.extend(y)
        if group:
            low.extend(1/(1+a+b) for a,b in zip(x,reversed(y)))
            high.extend(1/(1+a+b) for a,b in zip(x,y))
    if sizes != 25000:
        raise ValueError('Wrong query count')
    if not group:
        retained.sort()
        added.sort()
        low = [1/(1+a+b) for a,b in zip(retained,reversed(added))]
        high = [1/(1+a+b) for a,b in zip(retained,added)]
    return math.fsum(low)/sizes, math.fsum(high)/sizes


def verify(path=HIST):
    raw = json.loads(path.read_text(encoding='utf-8'))
    if set(raw) != set(MODELS):
        raise ValueError('Incorrect model keys')
    results = {}
    for b in (0,8):
        ranges = {m: endpoints(raw[m],b != 0) for m in MODELS}
        total = 0
        for i,j in combinations(MODELS,2):
            li,hi = ranges[i]
            lj,hj = ranges[j]
            l,h = li-hj,hi-lj
            results[i+'-'+j,b] = (l,h)
            total += int(l>1e-12 or h< -1e-12)
            print(f'B={b}  {i} minus {j}  [{l:+.8f}, {h:+.8f}]')
        print(f'B={b}  Certified {total} of 6')
    return results


def check_table(results):
    with (OUT/'coco_identification.tsv').open(encoding='utf-8',newline='') as f:
        ref = {(r['pair'],int(r['B'])):r for r in csv.DictReader(f,delimiter='\t') if r['B'] in ('0','8')}
    assert results.keys() == ref.keys()
    for key,(low,high) in results.items():
        r = ref[key]
        assert max(abs(low-float(r['lower'])),abs(high-float(r['upper']))) <= 1e-12
        assert low-1e-12 <= float(r['observed']) <= high+1e-12
    print('All twelve intervals agree with the independent joined-count analysis.')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true',help='Rebuild local JSON from archived counts (NumPy)')
    p.add_argument('--compare',action='store_true',help='Cross-check against the full local study table')
    args=p.parse_args()
    if args.build:
        build()
    result=verify()
    if args.compare:
        check_table(result)
