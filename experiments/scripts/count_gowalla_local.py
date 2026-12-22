"""Post hoc counts for the Gowalla experiment: one E2 model on the nearby candidates, by training degree.

Definitions: GOWALLA_POSTHOC_20261211.md, written on 2026-12-11 after the main results and before any
of these counts existed. The candidates are those of S1 (MEASURED_C_GOWALLA_DESIGN.md, Section 5): for
query user u, the locations in the 1 x 1 degree cells that hold an E2 training location of u, minus
every location u has in R. For every positive p of u it counts, per region (O, U) and per class of E2
training degree (1, 2, ..., 99, and 100 or more), the candidates above p (score > s_p) and tied with it
(score == s_p), and it stores the sums over u's positives. analyze_gowalla_local.py turns them into the
two matched estimands.

Scores. Popularity: the training degree. A trained run: the final embeddings of the checkpoint that the
main scoring used, computed by the same code (gowalla_torch.py) but on the CPU; the dot products are
taken in float64 and rounded to float32. No training, no GPU.

Checks, all before anything is written:
  1. the target is the build of the main scoring, and the checkpoint has the SHA-256 recorded there;
  2. every user has as many nearby candidates, in O and in U, as in the main scoring (S1);
  3. summed over the degree classes, the counts of every (user, positive) equal the S1 counts of the
     main scoring: exactly for popularity; for a trained run, whose main scores were computed on a GPU,
     up to rounding, at most one comparison in a million (the number found is recorded).

usage: python -I count_gowalla_local.py --target DIR --run RUNS/E2/MODEL_sSEED --out DIR
                                        [--threads N] [--users N]      (--users: a partial test run)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):      # one thread per user block
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gowalla_common as G  # noqa: E402

NC = 100                     # classes: training degree 1..99, and 100 or more
ROUNDING = 1e-6              # check 3: largest share of comparisons that may differ for a trained run
SHIFT = 1 << 32


def ordered(x):
    """float32 -> int64 in [0, 2^32), strictly order-preserving; callers add 0.0 so that -0.0 equals 0.0."""
    i = np.ascontiguousarray(x).view(np.int32).astype(np.int64)
    return np.where(i >= 0, i + (1 << 31), (1 << 31) - 1 - (i & 0x7FFFFFFF))


def final_embeddings(S, run, src, threads):
    """User rows of the queries and item rows of one trained run, as the main scorer computes them."""
    import torch

    import gowalla_torch as GT
    best = os.path.join(run, 'best.pt')
    if G.sha256_file(best) != src['best_sha256']:
        raise SystemExit('%s is not the checkpoint of the main scoring' % best)
    torch.set_num_threads(threads)
    ck = torch.load(best, map_location='cpu', weights_only=False)
    if (ck['kind'], ck['K'], ck['seed'], ck['epoch']) != ('E2', src['K'], src['seed'], src['epoch']):
        raise SystemExit('%s: kind, K, seed or epoch' % best)
    model = GT.LightGCN(S['n_users'], S['n_items'], ck['K'], ck['seed'])
    with torch.no_grad():
        model.E.copy_(ck['E'])
        F = model.final(GT.norm_adj(S['n_users'], S['n_items'], S['train_u'], S['train_i'], 'cpu')).detach()
        return F[torch.from_numpy(S['q_user'])].double().numpy(), F[S['n_users']:].double().numpy(), torch.__version__


class Local:
    """Locations sorted by cell, so that a user's nearby locations are a few contiguous slices."""

    def __init__(self, T, S, scores):
        cell = np.where(T['loc_cell'] >= 0, T['loc_cell'], G.NCELL).astype(np.int64)     # the last cell is never local
        self.order = np.argsort(cell, kind='stable')
        self.start = np.r_[0, np.cumsum(np.bincount(cell, minlength=G.NCELL + 1))]
        self.rank = np.empty(len(cell), dtype=np.int64)
        self.rank[self.order] = np.arange(len(cell))
        deg = S['train_degree']
        if deg.min() < 1:
            raise SystemExit('a location without an E2 training pair')
        self.seg = (S['region'].astype(np.int64) * NC + np.minimum(deg, NC) - 1)[self.order]
        qi, qx = S['train_known']
        q, c = np.repeat(np.arange(S['n_queries']), np.diff(qi)), cell[qx]
        key = np.unique(q[c < G.NCELL] * (G.NCELL + 1) + c[c < G.NCELL])
        self.cells = G.csr(key // (G.NCELL + 1), key % (G.NCELL + 1), S['n_queries'])
        self.S, self.n_items = S, len(cell)
        if scores is None:                                                  # popularity
            self.user, self.item = None, deg[self.order].astype(np.float32)
        else:
            self.user, self.item = scores[0], scores[1][self.order]

    def score(self, q, at):
        """Scores of query q for the sorted positions at (a slice or an index array)."""
        x = self.item[at]
        return x if self.user is None else (x @ self.user[q]).astype(np.float32)

    def block(self, qs):
        """Per query: n, above and ties by segment (region x class); per positive: above and ties by region."""
        S, seg_ids = self.S, np.arange(2 * NC, dtype=np.int64)
        known = np.zeros(self.n_items, dtype=bool)
        n, above, ties = (np.zeros((len(qs), 2 * NC), dtype=np.int64) for _ in range(3))
        rows = []
        for r, q in enumerate(qs):
            parts = [slice(self.start[c], self.start[c + 1]) for c in self.cells[1][self.cells[0][q]:self.cells[0][q + 1]]]
            pos = S['test'][1][S['test'][0][q]:S['test'][0][q + 1]]
            row = np.zeros((len(pos), 4), dtype=np.int64)
            rows.append(row)
            if not parts:
                continue
            mine = S['known'][1][S['known'][0][q]:S['known'][0][q + 1]]
            known[mine] = True
            keep = ~known[np.concatenate([self.order[p] for p in parts])]
            known[mine] = False
            s = np.concatenate([self.score(q, p) for p in parts])[keep] + np.float32(0.0)
            k = np.sort(np.concatenate([self.seg[p] for p in parts])[keep] * SHIFT + ordered(s))
            edge = np.searchsorted(k, np.arange(2 * NC + 1, dtype=np.int64) * SHIFT)
            n[r] = np.diff(edge)
            lo = seg_ids[None, :] * SHIFT + ordered(self.score(q, self.rank[pos]) + np.float32(0.0))[:, None]
            le = np.searchsorted(k, lo + 1)
            a, t = edge[None, 1:] - le, le - np.searchsorted(k, lo)
            above[r], ties[r] = a.sum(0), t.sum(0)
            row[:, 0], row[:, 1] = a[:, :NC].sum(1), a[:, NC:].sum(1)
            row[:, 2], row[:, 3] = t[:, :NC].sum(1), t[:, NC:].sum(1)
        return n, above, ties, np.concatenate(rows)

    def run(self, qs, threads, size=128):
        blocks = [qs[a:a + size] for a in range(0, len(qs), size)]
        with ThreadPoolExecutor(threads) as ex:
            out = list(ex.map(self.block, blocks))
        return [np.concatenate(x) for x in zip(*out)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    ap.add_argument('--users', type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()

    def need(cond, what):
        if not cond:
            raise SystemExit('%s: %s; nothing written' % (a.run, what))

    T = G.load_target(a.target)
    S = G.build_space(T, 'E2')
    with open(os.path.join(a.run, 'score', 'meta.json'), encoding='utf-8') as f:
        sm = json.load(f)
    src = sm['source']
    need(sm['kind'] == 'E2' and sm['mode'] == 'full' and sm['passed'] is True, 'not a finished E2 scoring')
    need(sm['target_files_sha256'] == T['files_sha256'], 'another build of the target')
    counts = os.path.join(a.run, 'score', 'counts.npz')
    need(G.sha256_file(counts) == sm['files_sha256']['counts.npz'], 'counts.npz differs from its recorded sha256')
    version = None
    if src['model'] == 'popularity':
        scores = None
    else:
        need(src['model'] == 'run', 'not a trained run')
        *scores, version = final_embeddings(S, a.run, src, a.threads)
    L = Local(T, S, scores)
    del scores
    t1 = time.perf_counter()
    qs = np.arange(a.users or S['n_queries'])
    n, above, ties, rows = L.run(qs, a.threads)
    seconds = time.perf_counter() - t1

    with np.load(counts, allow_pickle=False) as z:
        c = {k: z[k][:len(rows)].astype(np.int64) for k in ('q', 'loc', 's1_n', 's1_above', 's1_ties')}
    ti, tx = S['test']
    need(np.array_equal(c['q'], np.repeat(qs, np.diff(ti)[qs])) and np.array_equal(c['loc'], tx[:len(rows)]), 'rows of counts.npz')
    by_region = np.stack([n[:, :NC].sum(1), n[:, NC:].sum(1)], 1)
    need(np.array_equal(c['s1_n'], by_region[c['q']]), 'the numbers of nearby candidates differ from the main scoring')
    d = np.abs(rows - np.concatenate([c['s1_above'], c['s1_ties']], 1))
    compared = int(c['s1_n'].sum())
    off = {'rows': int(len(rows)), 'rows_that_differ': int((d > 0).any(1).sum()), 'largest_difference': int(d.max()),
           'comparisons': compared, 'comparisons_that_differ': int(d.sum())}
    print('%s: S1 counts against the main scoring %s' % (os.path.basename(os.path.normpath(a.run)), off), flush=True)
    need(d.sum() == 0 if src['model'] == 'popularity' else d.sum() <= ROUNDING * compared, 'the S1 counts differ from the main scoring')

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'class_counts.npz')
    shape = (len(qs), 2, NC)
    np.savez_compressed(path, above=above.reshape(shape).astype(np.int32), ties=ties.reshape(shape).astype(np.int32))
    G.write_json(os.path.join(a.out, 'meta.json'), {
        'definitions': 'GOWALLA_POSTHOC_20261211.md', 'source': src, 'classes': NC, 'users': int(len(qs)),
        'partial': len(qs) != S['n_queries'], 'target_files_sha256': T['files_sha256'],
        'main_counts_sha256': sm['files_sha256']['counts.npz'], 'against_main_S1': off,
        'n_sha256': hashlib.sha256(n.reshape(shape).astype(np.int32).tobytes()).hexdigest(),
        'files_sha256': {'class_counts.npz': G.sha256_file(path)},
        'code_sha256': G.sha256_files([os.path.abspath(__file__), G.__file__]
                                      + ([os.path.join(os.path.dirname(G.__file__), 'gowalla_torch.py')] if version else [])),
        'numpy': np.__version__, 'torch': version, 'threads': a.threads, 'count_seconds': seconds,
        'seconds': time.perf_counter() - t0, 'passed': True})
    print('%d users, %d rows: counted in %.0f s, %.0f s in all' % (len(qs), len(rows), seconds, time.perf_counter() - t0), flush=True)


if __name__ == '__main__':
    main()
