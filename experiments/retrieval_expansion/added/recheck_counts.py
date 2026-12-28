"""Second independent check: nDCG@10, MRR@10 and Recall@10 of the Nano queries on O and on the full collections from the exported counts.
python -B -P -X utf8 recheck_counts.py EXPORT.npz RESULTS"""
import json
import sys

import numpy as np

E, Q = np.load(sys.argv[1]), np.load(sys.argv[2] + '/queries.npz')
sets, systems = list(dict.fromkeys(k.split('/')[0] for k in Q.files)), list(dict.fromkeys(k.split('/')[1] for k in Q.files))
worst = dict.fromkeys(('ndcg_O', 'ndcg_C', 'mrr_O', 'mrr_C', 'recall_O', 'recall_C'), 0.)
gain = lambda p: np.where(p <= 10, 1 / np.log2(p + 1.), 0.)
for n in sets:
    q, g, inO, rank = (E[f'{n}/{k}'] for k in ('pair_q', 'grade', 'in_O', 'idrank'))
    gone = json.loads(bytes(E[f'{n}/gone']).decode())
    for s in systems:
        sO, tO, sU, tU = E[f'{n}/{s}/counts']
        t = E[f'{n}/{s}/thr']
        for w in 'OC':
            v = {k: [] for k in ('ndcg', 'mrr', 'recall')}
            for i in range(len(gone)):
                m = np.flatnonzero((q == i) & (inO if w == 'O' else True))
                m = m[np.lexsort((-rank[m], -t[m]))]                                   # best relevant document first, ties by id
                p = np.arange(1, len(m) + 1) + (sO + tO)[m] + (0 if w == 'O' else (sU + tU)[m])
                best = np.sort([*g[m], *gone[i]])[::-1][:10]
                v['ndcg'].append(np.sum(g[m] * gain(p)) / np.sum(best / np.log2(np.arange(2, len(best) + 2))) if len(m) else 0.)
                v['mrr'].append(1 / p.min() if len(m) and p.min() <= 10 else 0.)
                v['recall'].append((p <= 10).sum() / (len(m) + len(gone[i])) if len(m) else 0.)
            for k in v:
                worst[f'{k}_{w}'] = max(worst[f'{k}_{w}'], float(np.abs(np.array(v[k]) - Q[f'{n}/{s}/{k}_{w}']).max()))
print('largest difference of a query value:', {k: f'{v:.1e}' for k, v in worst.items()})
print('COUNTS_OK' if max(worst.values()) < 1e-6 else 'COUNTS DIFFER')
