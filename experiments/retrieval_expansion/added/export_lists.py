"""Small extract of the merged runs for local checks (2026-12-25, read-only). python export_lists.py DATA MERGED OUT.npz

Per data set and system: for every Nano query the top 1,000 documents as two bit rows (in O, judged relevant); for every unjudged document of O its best rank
in the system's lists of non-judged documents over the Nano queries (0 = not in any top 1,000); the counts of documents above each relevant document.
"""
import json
import sys
from pathlib import Path

import numpy as np

data, merged, to = map(Path, sys.argv[1:4])
out = {}
for f in sorted(merged.glob('*.npz')):
    system, name = f.stem.split('__')
    j = json.loads((data / f'{name}.json').read_text(encoding='utf8'))
    z = np.load(data / f'{name}.npz')
    in_O = np.unpackbits(z['in_O'], count=int(z['n_docs'])).astype(bool)
    with np.load(f) as m:
        s = {k: m[k] for k in ('top_i', 'top_s', 'pair_q', 'pair_doc', 'grade', 'thr', 'strict_O', 'strict_U', 'tie_O', 'tie_U')}
    n = s['top_i'].shape[0]
    ok = np.isfinite(s['top_s']) & (s['top_i'] >= 0)
    top = np.where(ok, s['top_i'], 0)
    rel = np.stack([np.isin(top[q], s['pair_doc'][s['pair_q'] == q]) for q in range(n)]) & ok
    out[f'{name}/{system}/kept'], out[f'{name}/{system}/judged'] = np.packbits(in_O[top] & ok, axis=1), np.packbits(rel, axis=1)
    out[f'{name}/{system}/length'] = ok.sum(1).astype(np.int16)
    R = np.setdiff1d(np.flatnonzero(in_O), np.unique(s['pair_doc']))                      # unjudged documents of O
    best = np.full(len(in_O), 32767, dtype=np.int16)
    for q in range(n):
        t = top[q][ok[q] & ~rel[q]]
        best[t] = np.minimum(best[t], np.arange(1, len(t) + 1, dtype=np.int16))
    b = best[R]
    out[f'{name}/{system}/best_rank'] = np.where(b == 32767, 0, b).astype(np.int16)
    out[f'{name}/{system}/counts'] = np.stack([s[k] for k in ('strict_O', 'tie_O', 'strict_U', 'tie_U')]).astype(np.int32)
    out[f'{name}/{system}/thr'] = s['thr'].astype(np.float32)
    if f'{name}/pair_q' not in out:
        rank = np.load(data / j['group'] / 'idrank.npy')
        out.update({f'{name}/pair_q': s['pair_q'].astype(np.int32), f'{name}/pair_doc': s['pair_doc'].astype(np.int32), f'{name}/grade': s['grade'].astype(np.float32), f'{name}/in_O': in_O[s['pair_doc']],
                    f'{name}/idrank': np.asarray(rank[s['pair_doc']]).astype(np.int64), f'{name}/documents': np.array([len(in_O), in_O.sum(), len(R)]),
                    f'{name}/gone': np.frombuffer(json.dumps([q['gone'] for q in j['queries'][:n]]).encode(), dtype=np.uint8)})
np.savez_compressed(to, **out)
print('EXPORT_OK', len(list(merged.glob('*.npz'))), 'files', to.stat().st_size, 'bytes')
