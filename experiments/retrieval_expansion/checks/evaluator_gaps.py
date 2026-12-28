"""Why do 8 of 78 as-released scores differ from the evaluator of Sentence Transformers? (log, 2026-12-22)

Scores NanoBEIR as released in three ways: as released.py does (similarities in single precision); as the evaluator does (its
encode() and similarity(), both in the half precision of the model); and with the evaluator's vectors but similarities in
single precision. If the second equals the evaluator's scores and the third equals ours, half precision is the cause.
python evaluator_gaps.py --data DATA --copy ST_COPY --released RELEASED --official results_official.tsv --out FILE
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import encode
from official import load_copy
from released import score
from systems import DATASETS, SYSTEMS

MEASURES = {'ndcg': 'ndcg@10', 'mrr': 'mrr@10', 'recall': 'recall@10'}


def contradiction(s, mine, theirs):
    """Largest amount by which our scores s contradict the evaluator's top 10; 0 if the lists agree."""
    x = s[theirs]
    gap = max((x[i + 1:].max() - x[i] for i in range(len(x) - 1)), default=0.)
    missing = np.setdiff1d(mine, theirs)
    return float(max(gap, s[missing].max() - x.min() if len(missing) else 0., 0.))


def main():
    ap = argparse.ArgumentParser()
    for x in ('data', 'copy', 'released', 'official', 'out'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--systems', nargs='+', default=['mpnet', 'bge-base'])
    ap.add_argument('--datasets', nargs='*', default=list(DATASETS))
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    theirs = {(r['dataset'], r['check']): float(r['theirs']) for r in csv.DictReader(a.official.open(encoding='utf8'), delimiter='\t') if '@10' in r['check']}
    rows, gaps, other, saved_differ = [], [], {'evaluator': 0, 'single': 0}, 0
    for s in a.systems:
        model, saved, v = encode.load_model(s, device), np.load(a.released / f'{s}.npz'), SYSTEMS[s]
        for n in a.datasets:
            docs, queries, rel = load_copy(a.copy, n)
            docs = {k: t for k, t in docs.items() if t}
            first = json.loads((a.data / f'{n}.json').read_text(encoding='utf8'))['queries'][:len(queries)]
            order = [list(queries).index(q['id']) for q in first]                 # the evaluator's query order -> ours
            qids, ids = [q['id'] for q in first], list(docs)
            Q, D = encode.embed(model, s, [queries[q] for q in qids], v['query']), encode.embed(model, s, list(docs.values()), v['doc'])
            q, d = (model.encode(list(t.values()), prompt=p or None, batch_size=32, convert_to_tensor=True, show_progress_bar=False)
                    for t, p in ((queries, v['query']), (docs, v['doc'])))
            unit = [torch.nn.functional.normalize(x.float(), dim=1) for x in (q, d)]
            S = {'ours': Q @ D.T, 'evaluator': model.similarity(q, d)[order], 'single': (unit[0] @ unit[1].T)[order]}
            S = {k: x.float().cpu().numpy() for k, x in S.items()}
            m = {k: score(x, qids, ids, rel) for k, x in S.items()}
            saved_differ += sum(not np.allclose(m['ours'][k], saved[f'{n}/{k}'], atol=1e-9) for k in MEASURES)
            rank = np.empty(len(ids), dtype=np.int64)
            rank[sorted(range(len(ids)), key=ids.__getitem__)] = np.arange(len(ids))
            for i in range(len(qids)):
                top = {k: np.lexsort((rank, -x[i]))[:10] for k, x in S.items()}
                for k in other:
                    other[k] += not np.array_equal(top[k], top['ours'])
                gaps.append(contradiction(S['ours'][i], top['ours'], top['evaluator']))
            for k, label in MEASURES.items():
                r = dict(system=s, dataset=n, measure=label, **{x: round(100 * float(m[x][k].mean()), 4) for x in S}, published=theirs[n, f'{s} {label}'])
                rows.append(r)
    with a.out.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    worst = lambda x, y: max(abs(r[x] - r[y]) for r in rows)
    away = lambda x, y: sum(abs(r[x] - r[y]) > .01 for r in rows)
    print(f'{len(rows)} scores, {len(gaps)} rankings of queries, model precision {q.dtype}, similarity precision {model.similarity(q[:1], d[:1]).dtype}')
    print(f'our scores against the saved ones: {saved_differ} of {len(rows)} differ')
    for x, y, t in (('evaluator', 'published', "the evaluator's way against its published scores"), ('ours', 'evaluator', "our way against the evaluator's way"),
                    ('ours', 'single', "our way against the evaluator's vectors with single-precision similarities")):
        print(f'{t}: largest difference {worst(x, y):.4f} points, {away(x, y)} above 0.01')
    print(f'queries with another top 10 than ours: {other["evaluator"]} the evaluator\'s way, {other["single"]} with single-precision similarities')
    print(f'largest score difference that the evaluator\'s order contradicts: {max(gaps):.6f}; step of half precision between 0.5 and 1: {float(np.spacing(np.float16(0.5))):.6f}')


if __name__ == '__main__':
    main()
