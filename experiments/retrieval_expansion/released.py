"""NanoBEIR exactly as released: its own document text, binary judgements, and nothing removed from the candidates.

Follows the NanoBEIR evaluator of Sentence Transformers 6.3 (ties: smaller document id first; a document with the
query's id stays a candidate). Prompts are those of systems.py, as in every other run.
python released.py --hf SNAPSHOTS --data DATA --out OUT --system bge-base
"""
import argparse
import json
from pathlib import Path

import numpy as np

from prepare import nano
from systems import DATASETS, SYSTEMS


def score(S, qids, ids, rel, k=10):
    """nDCG@k, MRR@k and recall@k per query from a full score matrix."""
    rank = np.empty(len(ids), dtype=np.int64)
    rank[sorted(range(len(ids)), key=ids.__getitem__)] = np.arange(len(ids))
    out = np.zeros((3, len(qids)))
    disc = 1 / np.log2(np.arange(2, k + 2))
    for i, q in enumerate(qids):
        top = np.lexsort((rank, -S[i]))[:k]
        hit = np.array([ids[t] in rel[q] for t in top], dtype=float)
        out[0, i] = (hit * disc[:len(hit)]).sum() / disc[:min(k, len(rel[q]))].sum()
        out[1, i] = 1 / (1 + hit.argmax()) if hit.any() else 0.
        out[2, i] = hit.sum() / len(rel[q])
    return dict(zip(('ndcg', 'mrr', 'recall'), out))


def main():
    ap = argparse.ArgumentParser()
    for x in ('hf', 'data', 'out'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--system', required=True)
    ap.add_argument('--datasets', nargs='*', default=list(DATASETS))
    a = ap.parse_args()
    s, out = SYSTEMS[a.system], {}
    if s['kind'] == 'dense':
        import torch
        import encode
        model = encode.load_model(a.system, 'cuda' if torch.cuda.is_available() else 'cpu')
    for name in a.datasets:
        docs, queries, rel = nano(a.hf / f'zeta-alpha-ai__{name}')
        docs = {d: t for d, t in docs.items() if t}                              # the evaluator skips empty documents
        qids = [q['id'] for q in json.loads((a.data / f'{name}.json').read_text(encoding='utf8'))['queries'][:len(queries)]]
        assert set(qids) == set(queries), name
        ids, texts = list(docs), list(docs.values())
        if s['kind'] == 'dense':
            Q = encode.embed(model, a.system, [queries[q] for q in qids], s['query'])
            S = (Q @ encode.embed(model, a.system, texts, s['doc']).T).cpu().numpy()
        else:
            import bm25s
            index = bm25s.BM25()
            index.index(bm25s.tokenize(texts, stopwords='en', show_progress=False), show_progress=False)
            tokens = bm25s.tokenize([queries[q] for q in qids], stopwords='en', show_progress=False, return_ids=False)
            S = np.stack([index.get_scores(t) if t else np.zeros(len(ids)) for t in tokens]).astype(np.float32)
        out.update({f'{name}/{key}': v for key, v in score(S, qids, ids, rel).items()})
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / f'{a.system}.npz', **out)
    print('done', a.system, len(a.datasets), 'datasets')


if __name__ == '__main__':
    main()
