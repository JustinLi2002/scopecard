"""Per-query metrics from merged states: Nano queries on O and on the full corpus, all queries on the full corpus.

gone: for each query, the grades of documents judged relevant that can never be returned (not in the corpus, or the query's
own document). As in BEIR they count in the ideal and in recall.
"""
import numpy as np


def dcg(gains, positions, k=10):
    p = np.asarray(positions, dtype=float)
    g = np.asarray(gains, dtype=float)
    keep = p <= k
    return float((g[keep] / np.log2(p[keep] + 1)).sum())


def ideal(gains, k=10):
    g = np.sort(np.asarray(gains, dtype=float))[::-1][:k]
    return float((g / np.log2(np.arange(2, len(g) + 2))).sum())


def rel_above(thr, rank):
    """For each relevant document, how many other relevant documents outrank it."""
    t, r = np.asarray(thr)[:, None], np.asarray(rank)[:, None]
    return ((t.T > t) | ((t.T == t) & (r.T > r))).sum(1)


def nano_metrics(state, idrank, in_O, gone, k=10):
    """One dict per Nano query. Positions use linear gains and trec_eval ties. a and b are outrankers of the best
    relevant document among retained and excluded documents."""
    out = []
    thr, q, doc = state['thr'], state['pair_q'], state['pair_doc']
    aO = state['strict_O'] + state['tie_O']
    aU = state['strict_U'] + state['tie_U']
    for i in range(state['top_s'].shape[0]):
        m = np.flatnonzero(q == i)
        t, d, g = thr[m], doc[m], state['grade'][m]
        r = idrank[d]
        inO = in_O[d]
        row = dict(n_rel=len(m) + len(gone[i]), rel_in_O=int(inO.sum()))
        for where, sel, extra in (('O', np.flatnonzero(inO), aO[m]), ('C', np.arange(len(m)), aO[m] + aU[m])):
            if not len(sel):
                row.update({f'{x}_{where}': 0. for x in ('ndcg', 'mrr', 'recall', 'recall100', 'rr')})
                continue
            pos = 1 + rel_above(t[sel], r[sel]) + extra[sel]
            row[f'ndcg_{where}'] = dcg(g[sel], pos, k) / ideal([*g[sel], *gone[i]], k)
            first = pos.min()
            row[f'mrr_{where}'] = 1 / first if first <= k else 0.
            row[f'recall_{where}'] = float((pos <= k).sum() / (len(sel) + len(gone[i])))
            row[f'recall100_{where}'] = float((pos <= 100).sum() / (len(sel) + len(gone[i])))
            row[f'rr_{where}'] = 1 / first
        best = m[np.lexsort((-r, -t))[0]]
        row.update(a=int(aO[best]), b=int(aU[best]), best_in_O=bool(in_O[doc[best]]))
        out.append(row)
    return out


def all_metrics(state, rel_all, idrank, gone, k=10):
    """Full-corpus metrics for every query from its top list. rel_all: list of {document index: grade}."""
    out = []
    for i, rel in enumerate(rel_all):
        s, idx = state['all_s'][i], state['all_i'][i]
        ok = idx >= 0
        s, idx = s[ok], idx[ok]
        order = np.lexsort((-idrank[idx], -s))[:k]
        hits = [(p + 1, rel.get(int(idx[j]), 0)) for p, j in enumerate(order)]
        rel_hits = [(p, g) for p, g in hits if g > 0]
        g = [x for x in rel.values() if x > 0] + list(gone[i])
        out.append(dict(ndcg=dcg([x for _, x in rel_hits], [p for p, _ in rel_hits], k) / ideal(g, k) if g else 0.,
                        mrr=1 / rel_hits[0][0] if rel_hits else 0.,
                        recall=len(rel_hits) / len(g) if g else 0.,
                        open_tie=bool(len(order) == k and len(s) == state['all_s'].shape[1] and s[order[-1]] == s.min())))    # ties run past the list
    return out


def retained_pairs(state, idrank, in_O, gone):
    """Judged-relevant documents of the Nano queries that are in O: query, gain and rank among the documents of O."""
    m = np.flatnonzero(in_O[state['pair_doc']])
    q, d = state['pair_q'][m], state['pair_doc'][m]
    pos = 1 + (state['strict_O'] + state['tie_O'])[m]
    best = np.zeros(len(state['top_s']))
    for i in np.unique(q):
        k = np.flatnonzero(q == i)
        pos[k] += rel_above(state['thr'][m][k], idrank[d[k]])
        best[i] = ideal([*state['grade'][m][k], *gone[i]])
    return dict(m=m, q=q, d=d, g=state['grade'][m].astype(float), pos=pos, ideal=best)


def ndcg_from(P, extra=0, k=10):
    """nDCG@k per Nano query when `extra` further documents (possibly a fractional count) outrank each relevant one."""
    pos = P['pos'] + extra
    gain = np.bincount(P['q'], np.where(pos <= k, P['g'] / np.log2(pos + 1), 0.), len(P['ideal']))
    return np.divide(gain, P['ideal'], out=np.zeros(len(P['ideal'])), where=P['ideal'] > 0)


def outranks(state, P, cols, idrank, in_O):
    """Relevant documents x listed documents: does the listed document outrank it? cols: which recorded documents are listed.

    Documents in O are already counted in P; relevant documents and the query's own document never count."""
    rec = state['record'][cols]
    S = state['record_s'][:, cols][P['q']]
    t, r = state['thr'][P['m']][:, None], idrank[P['d']][:, None]
    out = (S > t) | ((S == t) & (idrank[rec][None, :] > r))
    out &= ~in_O[rec][None, :]
    for i in np.unique(P['q']):
        own = np.isin(rec, state['pair_doc'][state['pair_q'] == i])
        if own.any():
            out[np.ix_(P['q'] == i, own)] = False
    return out
