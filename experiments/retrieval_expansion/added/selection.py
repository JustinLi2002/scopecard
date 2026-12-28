"""Whose lists do NanoBEIR's documents come from? Post hoc, 2026-12-25, after the check of the stated rule (design, Section 11, entry 3) had been read.

python -B -P -X utf8 selection.py EXPORT.npz [--json FILE]
For each of the 16 systems: the share of NanoBEIR's unjudged documents that appear among the top k non-judged documents of at least one Nano query, and the share
of each stretch of the system's own rankings that NanoBEIR keeps. Collections without titles are listed apart, because NanoBEIR's text has none and
ours has: only there do our lists read the text that NanoBEIR's builders read.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('export', type=Path)
ap.add_argument('--json', type=Path)
a = ap.parse_args()
E = np.load(a.export)
sets = list(dict.fromkeys(k.split('/')[0] for k in E.files))
systems = list(dict.fromkeys(k.split('/')[1] for k in E.files if k.count('/') == 2))
UNTITLED = ('NanoMSMARCO', 'NanoFiQA2018', 'NanoQuoraRetrieval')
EDGES = (0, 10, 50, 100, 200, 300, 400, 450, 500, 550, 600, 800, 1000)
out = dict(untitled=UNTITLED, edges=EDGES, cover={}, kept={}, per_query={})
for n in sets:
    N, inO, R = E[f'{n}/documents']
    for s in systems:
        b = E[f'{n}/{s}/best_rank']
        assert len(b) == R
        out['cover'].setdefault(s, {})[n] = {str(k): float(((b > 0) & (b <= k)).mean()) for k in (100, 200, 500, 1000)}
        kept, judged = (np.unpackbits(E[f'{n}/{s}/{k}'], axis=1)[:, :1000].astype(bool) for k in ('kept', 'judged'))
        L = E[f'{n}/{s}/length']
        lists = [kept[q, :L[q]][~judged[q, :L[q]]] for q in range(len(L))]                    # non-judged documents in rank order: kept in O or not
        out['kept'].setdefault(s, {})[n] = [float(np.mean([x[i:j].mean() for x in lists if len(x) >= j])) if any(len(x) >= j for x in lists) else None for i, j in zip(EDGES, EDGES[1:])]
        out['per_query'].setdefault(s, {})[n] = [int(x[:500].sum()) for x in lists]
print('share of NanoBEIR\'s unjudged documents in the union of a system\'s top 500 / top 1,000')
order = sorted(systems, key=lambda s: -np.mean([out['cover'][s][n]['500'] for n in UNTITLED]))
for s in order:
    print(f'{s:12s}', *(f"{out['cover'][s][n]['500']:.3f}/{out['cover'][s][n]['1000']:.3f}" for n in UNTITLED), '| 13 sets', f"{np.mean([out['cover'][s][n]['500'] for n in sets]):.3f}/{np.mean([out['cover'][s][n]['1000'] for n in sets]):.3f}")
print('\nshare kept by stretch of ranks', EDGES)
for s in ('gte-large', 'gte-base', 'bm25'):
    for n in UNTITLED:
        print(f'{s:10s} {n:18s}', *(f'{v:.3f}' if v is not None else '-' for v in out['kept'][s][n]))
print('\nkept documents among the top 500 non-judged ones, per query: smallest, quartiles, largest')
for s in ('gte-large', 'bm25'):
    for n in sets:
        print(f'{s:10s} {n:20s}', np.percentile(out['per_query'][s][n], [0, 25, 50, 75, 100]).astype(int), 'unjudged in O per query', f"{E[f'{n}/documents'][2] / len(out['per_query'][s][n]):.1f}")
if a.json:
    a.json.write_text(json.dumps(out), encoding='utf8', newline='\n')
