"""Checks on real data against Sentence Transformers: its own copy of NanoBEIR, and its own evaluator on that copy.

python official.py --hf SNAPSHOTS --copy DIR --released RELEASED --out FILE --systems mpnet bge-base
The evaluator loads this copy by default. Its scores should equal those of released.py up to rounding.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import encode
from prepare import nano
from systems import DATASETS, SYSTEMS

COPY = ('sentence-transformers/NanoBEIR-en', 'beb106fbcfaa599c508c667041bf8c85fd78736b')


def load_copy(folder, name):
    def rows(sub, *columns):
        files = sorted((folder / sub).glob(f'{name}-*.parquet'))
        assert files, (sub, name)
        return [r for f in files for r in zip(*(pq.read_table(f, columns=[c])[c].to_pylist() for c in columns))]
    rel = {}
    for q, d in rows('qrels', 'query-id', 'corpus-id'):
        rel.setdefault(q, set()).add(d)
    return dict(rows('corpus', '_id', 'text')), dict(rows('queries', '_id', 'text')), rel


def main():
    ap = argparse.ArgumentParser()
    for x in ('hf', 'copy', 'released', 'out'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--systems', nargs='+', required=True)
    ap.add_argument('--datasets', nargs='*', default=list(DATASETS))
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    snapshot_download(COPY[0], repo_type='dataset', revision=COPY[1], local_dir=a.copy, allow_patterns=['corpus/*', 'queries/*', 'qrels/*'])
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
    import torch
    copies, out = {n: load_copy(a.copy, n) for n in a.datasets}, []
    for n, (docs, queries, rel) in copies.items():
        d, q, r = nano(a.hf / f'zeta-alpha-ai__{n}')
        out.append(dict(dataset=n, check='same documents, texts, queries and judgements', ours=len(d), theirs=sum(d.get(k) == t for k, t in docs.items()),
                        difference=0 if (d, q, r) == (docs, queries, rel) else 1))
    for s in a.systems:
        z, model = np.load(a.released / f'{s}.npz'), encode.load_model(s, 'cuda' if torch.cuda.is_available() else 'cpu')
        for n, (docs, queries, rel) in copies.items():
            ev = InformationRetrievalEvaluator(queries, {k: t for k, t in docs.items() if t}, rel, ndcg_at_k=[10], mrr_at_k=[10], precision_recall_at_k=[10], write_csv=False,
                                               query_prompt=SYSTEMS[s]['query'] or None, corpus_prompt=SYSTEMS[s]['doc'] or None)(model)
            for ours, theirs in (('ndcg', 'cosine_ndcg@10'), ('mrr', 'cosine_mrr@10'), ('recall', 'cosine_recall@10')):
                x, y = 100 * float(z[f'{n}/{ours}'].mean()), 100 * float(ev[theirs])
                out.append(dict(dataset=n, check=f'{s} {ours}@10', ours=round(x, 4), theirs=round(y, 4), difference=round(x - y, 4)))
    with a.out.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    scores = [abs(r['difference']) for r in out[len(copies):]]
    print('copies that differ:', sum(r['difference'] for r in out[:len(copies)]), '| scores compared:', len(scores), '| largest difference in points:', max(scores), '| above 0.01:', sum(x > 0.01 for x in scores))


if __name__ == '__main__':
    main()
