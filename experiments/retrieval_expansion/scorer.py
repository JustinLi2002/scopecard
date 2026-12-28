"""Streaming exact counts for one dataset: ranks of relevant documents among retained (O) and excluded (U) documents.

Documents arrive in contiguous index ranges, so a corpus can be split into shards whose states merge exactly.
A document outranks a relevant one if its score is higher, or equal with a larger document id (trec_eval order).
Relevant documents never count as outrankers. A document whose id equals the query id is not a candidate, as in BEIR, and
neither are documents of a shared store that are not in the data set's own corpus.
"""
import numpy as np
import torch

COUNTS = ('strict_O', 'strict_U', 'tie_O', 'tie_U')


class State:
    def __init__(self, nano_rows, n_queries, rel, in_O, idrank, record=None, own=None, absent=None, k_nano=1000, k_all=20, device='cpu'):
        """rel: for each Nano query, a dict {document index: grade > 0}. record: documents whose scores are kept for every
        Nano query. own: for every query, the index of the document that has the query's id, or -1. absent: documents of the
        store that this data set does not have."""
        self.dev = device
        self.nano_rows = torch.as_tensor(np.asarray(nano_rows), dtype=torch.long, device=device)
        self.n_queries = n_queries
        self.rel = rel
        self.pair_q = torch.tensor([q for q, r in enumerate(rel) for _ in r], dtype=torch.long, device=device)
        self.pair_doc = torch.tensor([d for r in rel for d in r], dtype=torch.long, device=device)
        self.grade = np.array([g for r in rel for g in r.values()], dtype=np.float32)
        self.in_O = torch.as_tensor(np.asarray(in_O, dtype=bool), device=device)
        self.idrank = torch.as_tensor(np.asarray(idrank, dtype=np.int64), device=device)
        P = len(self.pair_q)
        self.counts = {c: torch.zeros(P, dtype=torch.long, device=device) for c in COUNTS}
        self.thr = None
        nn = len(self.nano_rows)
        self.top_s = torch.full((nn, k_nano), -torch.inf, device=device)
        self.top_i = torch.full((nn, k_nano), -1, dtype=torch.long, device=device)
        self.all_s = torch.full((n_queries, k_all), -torch.inf, device=device)
        self.all_i = torch.full((n_queries, k_all), -1, dtype=torch.long, device=device)
        self.own = torch.as_tensor(np.full(n_queries, -1) if own is None else np.asarray(own), dtype=torch.long, device=device)
        self.absent = torch.as_tensor(np.empty(0) if absent is None else np.asarray(absent), dtype=torch.long, device=device)
        self.record = None if record is None else torch.as_tensor(np.unique(np.asarray(record, dtype=np.int64)), device=device)
        if self.record is not None:
            self.record_s = torch.full((nn, len(self.record)), torch.nan, device=device)

    def blank(self, X, rows, a):
        """Set the scores of documents that cannot compete to -inf in a block whose first document is a."""
        own = self.own[rows] - a
        r = ((own >= 0) & (own < X.shape[1])).nonzero().squeeze(1)
        X[r, own[r]] = -torch.inf
        X[:, self.absent[(self.absent >= a) & (self.absent < a + X.shape[1])] - a] = -torch.inf
        return X

    def set_thresholds(self, scores):
        """scores: one value per (query, relevant document) pair, in pair order."""
        self.thr = torch.as_tensor(scores, dtype=torch.float32, device=self.dev)

    def update(self, start, S_nano, S_all=None):
        """S_nano: (Nano queries x documents start..start+n). S_all: iterable of (row start, scores) for all queries."""
        a, n = start, S_nano.shape[1]
        b = a + n
        S = self.blank(S_nano.float().clone(), self.nano_rows, a)
        fO = self.in_O[a:b]
        rank = self.idrank[a:b]
        m = (self.pair_doc >= a) & (self.pair_doc < b)
        masked = S.clone()
        masked[self.pair_q[m], self.pair_doc[m] - a] = -torch.inf
        for i in range(0, len(self.pair_q), 512):
            q = self.pair_q[i:i + 512]
            t = self.thr[i:i + 512, None]
            row = masked[q]
            gt = row > t
            eq = (row == t) & (rank[None, :] > self.idrank[self.pair_doc[i:i + 512]][:, None])
            for c, x in (('strict', gt), ('tie', eq)):
                self.counts[c + '_O'][i:i + 512] += (x & fO).sum(1)
                self.counts[c + '_U'][i:i + 512] += (x & ~fO).sum(1)
        idx = torch.arange(a, b, device=self.dev)
        self.top_s, self.top_i = merge_top(self.top_s, self.top_i, S, idx)
        if self.record is not None:
            m = (self.record >= a) & (self.record < b)
            self.record_s[:, m] = S[:, self.record[m] - a]
        if S_all is not None:
            for r0, X in S_all:
                r1 = r0 + X.shape[0]
                X = self.blank(X.float(), torch.arange(r0, r1, device=self.dev), a)
                s, i = merge_top(self.all_s[r0:r1], self.all_i[r0:r1], X, idx)
                self.all_s[r0:r1], self.all_i[r0:r1] = s, i

    def dump(self):
        out = {k: v.cpu().numpy() for k, v in self.counts.items()}
        out.update(thr=self.thr.cpu().numpy(), pair_q=self.pair_q.cpu().numpy(), pair_doc=self.pair_doc.cpu().numpy(), grade=self.grade,
                   top_s=self.top_s.cpu().numpy(), top_i=self.top_i.cpu().numpy(), all_s=self.all_s.cpu().numpy(), all_i=self.all_i.cpu().numpy())
        if self.record is not None:
            out.update(record=self.record.cpu().numpy(), record_s=self.record_s.cpu().numpy())
        return out

    def load(self, d):
        for k in COUNTS:
            self.counts[k] = torch.as_tensor(d[k], device=self.dev)
        for k in ('thr', 'top_s', 'top_i', 'all_s', 'all_i') + (('record_s',) if self.record is not None else ()):
            setattr(self, k, torch.as_tensor(d[k], device=self.dev))


def merge_top(s, i, S, idx):
    k = s.shape[1]
    if S.shape[1] > k:
        ns, nj = torch.topk(S, k, dim=1)
        ni = idx[nj]
    else:
        ns, ni = S, idx.expand(S.shape[0], -1)
    cs, ci = torch.cat([s, ns], 1), torch.cat([i, ni], 1)
    top, j = torch.topk(cs, k, dim=1)
    return top, ci.gather(1, j)


def merge_shards(parts):
    """Combine dumps of disjoint document ranges that share queries, thresholds and recorded documents."""
    out = dict(parts[0])
    for k in ('thr', 'pair_q', 'pair_doc', 'grade'):
        for p in parts[1:]:
            np.testing.assert_array_equal(out[k], p[k])
    for k in COUNTS:
        out[k] = sum(p[k] for p in parts)
    for s, i in (('top_s', 'top_i'), ('all_s', 'all_i')):
        S, I = np.concatenate([p[s] for p in parts], 1), np.concatenate([p[i] for p in parts], 1)
        k = out[s].shape[1]
        j = np.argsort(-S, axis=1, kind='stable')[:, :k]
        out[s], out[i] = np.take_along_axis(S, j, 1), np.take_along_axis(I, j, 1)
    if 'record_s' in out:                                    # each document was scored in one shard; own documents stay -inf
        for p in parts[1:]:
            np.testing.assert_array_equal(out['record'], p['record'])
        X = np.stack([p['record_s'] for p in parts])
        assert ((~np.isnan(X)).sum(0) == 1).all(), 'a recorded document is missing or scored twice'
        out['record_s'] = np.where(np.isnan(X), 0, X).sum(0)
    return out
