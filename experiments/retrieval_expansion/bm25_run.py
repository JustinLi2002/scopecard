"""BM25 (bm25s defaults: Lucene variant, k1 1.5, b 0.75, English stopwords, no stemming) for one dataset, on CPU.

python bm25_run.py --data DATA --out OUT --dataset NanoSciFact
Also diagnoses NanoBEIR's unpublished document selection: how O sits among the BM25 rankings of the Nano queries.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scorer import State


def top_documents(index, tokens, here, own, idrank, k, threads):
    """The k best documents per query by score, then larger document id, as in trec_eval; the query's own document is left out.

    The library cuts its list at an arbitrary point among equal scores. When equal scores reach the cut, all are scored."""
    wide = min(5 * k + 1, len(here))
    docs, scores = index.retrieve(tokens, k=wide, n_threads=threads, show_progress=False)
    out_i, out_s = np.full((len(tokens), k), -1, dtype=np.int64), np.full((len(tokens), k), -np.inf, dtype=np.float32)
    again = 0
    for i, t in enumerate(tokens):
        d, s = here[np.asarray(docs[i], dtype=np.int64)], np.asarray(scores[i], dtype=np.float32)
        order = np.lexsort((-idrank[d], -s))
        order = order[d[order] != own[i]][:k]
        if wide < len(here) and s[order[-1]] <= s.min():
            again += 1
            s = score(index, [t], len(here))[0]
            s[here == own[i]] = -np.inf
            c = np.flatnonzero(s >= np.partition(s, len(s) - k)[len(s) - k])
            d, s = here[c], s[c]
            order = np.lexsort((-idrank[d], -s))[:k]
        out_i[i, :len(order)], out_s[i, :len(order)] = d[order], s[order]
    return out_i, out_s, again


def score(index, tokens, n):
    return np.stack([index.get_scores(t) if t else np.zeros(n) for t in tokens]).astype(np.float32)     # stopwords only: no match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    import bm25s
    t0 = time.time()
    j = json.loads((a.data / f'{a.dataset}.json').read_text(encoding='utf8'))
    z = np.load(a.data / f'{a.dataset}.npz')
    n = int(z['n_docs'])
    in_O = np.unpackbits(z['in_O'], count=n).astype(bool)
    idrank = np.load(a.data / j['group'] / 'idrank.npy')
    here = np.setdiff1d(np.arange(n), z['absent'])                            # this data set's own corpus
    texts = pq.read_table(a.data / j['group'] / 'docs.parquet', columns=['text'])['text'].to_pylist()
    texts = texts if len(here) == n else [texts[i] for i in here]
    index = bm25s.BM25()
    index.index(bm25s.tokenize(texts, stopwords='en', show_progress=False), show_progress=False)
    del texts
    queries = j['queries']
    tokens = bm25s.tokenize([q['text'] for q in queries], stopwords='en', show_progress=False, return_ids=False)
    nn = j['nano']
    rel = [{int(d): float(g) for d, g in q['rel'].items()} for q in queries[:nn]]
    S = np.full((nn, n), -np.inf, dtype=np.float32)
    S[:, here] = score(index, tokens[:nn], len(here))
    own = np.array([q['own'] for q in queries])
    st = State(np.arange(nn), len(queries), rel, in_O, idrank, z['sample'], own, z['absent'])
    st.set_thresholds(S[st.pair_q.numpy(), st.pair_doc.numpy()])
    import torch
    for s in range(0, n, 500_000):
        st.update(s, torch.from_numpy(S[:, s:s + 500_000]))
    docs, scores, again = top_documents(index, tokens, here, own, idrank, st.all_s.shape[1], a.threads)
    st.all_i, st.all_s = torch.as_tensor(docs), torch.as_tensor(scores)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / f'bm25__{a.dataset}.npz', **{f'{a.dataset}/{key}': v for key, v in st.dump().items()})
    r = np.flatnonzero(own[:nn] >= 0)
    S[r, own[r]] = -np.inf
    diagnose(S[:, here], in_O[here], a.out / f'selection__{a.dataset}.json', a.dataset)
    print('done', a.dataset, round(time.time() - t0, 1), 's;', again, 'of', len(tokens), 'queries had ties at the cut')


def diagnose(S, in_O, path, name):
    """Compare retained documents with BM25 rank prefixes of the Nano queries and with a uniform sample."""
    n = len(in_O)
    out = dict(dataset=name, retained=int(in_O.sum()), documents=n)
    top = [np.argsort(-s, kind='stable') for s in S]
    for k in (10, 100, 1000, 10_000):
        union = np.unique(np.concatenate([t[:k] for t in top]))
        out[f'top{k}'] = dict(union=int(len(union)), retained_share=float(in_O[union].mean()), covers_retained=float(np.isin(np.flatnonzero(in_O), union).mean()))
    out['uniform_share'] = float(in_O.mean())
    path.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
