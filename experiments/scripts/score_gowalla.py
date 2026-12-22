"""Score one Gowalla model on the declared target (design Sections 4, 5, 8, 9, 15).

For every query user u and positive p (the release test pairs), among u's candidates (every
item of the space minus every location u has in R) it counts n, above (score > s_p) and ties
(score == s_p as float32), for O and U: on all candidates, within S1 (cells of u's E2
training locations; invalid coordinates are never local), within S3 (locations sharing a
coordinate with a location u has in R removed) and per S2 degree bin. Top-20 lists over O
and over C rank the candidates with the positives, exact ties by the fixed tie key.
E1 models (release space) score O only.
Counting is exact: each candidate gets an int64 key (segment, order-preserving image of its
float32 score); one sort per user block and binary searches give every count.

modes
  full    all 29,858 queries; writes counts.npz, topk.npz, meta.json. Asserts that the
          ranking over C restricted to O is the ranking over O (so Recall@20 and NDCG@20
          over C cannot exceed their values over O) for every user.
  timing  a random subset of queries (--users); writes timing.json only (no counts, no metric)
  brute   go criterion 3: a random subset (--users, default 500) scored by the blocked path and
          by direct numpy comparison; equal counts and top-20 lists, the exact integer
          decomposition, the O-prefix property, and two constructed exact ties at rank 20
          (one between -0.0 and +0.0). Writes checks.json (pass/fail only, no metric).
model sources: --model popularity | random (--K, --seed; untrained) | run (--run DIR/best.pt)

usage: python -I score_gowalla.py --target DIR --kind E1|E2 --mode full|timing|brute
                                  --model popularity|random|run [--run DIR] [--K K --seed S]
                                  --out DIR [--block 128] [--users N]
"""
import argparse
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gowalla_common as G  # noqa: E402
import gowalla_torch as GT  # noqa: E402

NSEG = 64   # segment = bin + 8 region + 16 local + 32 dup  (bin 0..7, region O=0 U=1, S1 local, S3 dup)
SENT = NSEG  # segment of non-candidates


def unique_csr(rows, cols, n_rows, n_cols):
    k = np.unique(np.asarray(rows, np.int64) * n_cols + np.asarray(cols, np.int64))
    return G.csr(k // n_cols, k % n_cols, n_rows)


class Scorer:
    def __init__(self, T, S, dev):
        self.S, self.dev, self.n = S, dev, S['n_items']
        self.e2 = S['kind'] == 'E2'
        self.key_np = G.tie_key(T['n_locs'])[S['item_loc']]
        self.key = torch.from_numpy(self.key_np).to(dev)
        self.o_np = S['o_items']
        self.o_cols = torch.from_numpy(self.o_np).to(dev)
        self.region_np = S['region'].astype(np.int64)
        self.region = torch.from_numpy(self.region_np).to(dev)
        Q = S['n_queries']
        if self.e2:
            deg = S['train_degree']
            if deg.min() < 1:
                raise SystemExit('an item without an E2 training pair (acceptance check 6)')
            self.bin_np = G.deg_bin(deg).astype(np.int64)
            cell = T['loc_cell'][S['item_loc']]
            self.cell_np = np.where(cell >= 0, cell, G.NCELL)          # column NCELL is never local
            self.coord_np = T['loc_coordid'][S['item_loc']].astype(np.int64)
            self.n_coord = int(self.coord_np.max()) + 1
            ti, tx = S['train_known']
            qr = np.repeat(np.arange(Q), np.diff(ti))
            c = T['loc_cell'][S['item_loc'][tx]]
            self.qcell = unique_csr(qr[c >= 0], c[c >= 0], Q, G.NCELL + 1)
            ki, kx = S['known']
            self.qcoord = unique_csr(np.repeat(np.arange(Q), np.diff(ki)), self.coord_np[kx], Q, self.n_coord)
            self.cell = torch.from_numpy(self.cell_np).to(dev)
            self.coord = torch.from_numpy(self.coord_np).to(dev)
        else:
            self.bin_np = np.zeros(self.n, dtype=np.int64)
        self.base = torch.from_numpy(self.bin_np + 8 * self.region_np).to(dev)

    def _t(self, x):
        return torch.from_numpy(np.asarray(x, dtype=np.int64)).to(self.dev)

    def block(self, qs, Sblk):
        """Exact counts and top-20 lists for queries qs with scores Sblk (len(qs) x n, float32)."""
        S, dev = self.S, self.dev
        B, n = Sblk.shape
        Sblk = Sblk + 0.0
        kr, kc = GT.rows_for(*S['known'], qs)
        pr, pc = GT.rows_for(*S['test'], qs)
        npos = np.bincount(pr, minlength=B)
        if npos.min() < 1:
            raise SystemExit('a query without positives')
        P = int(npos.max())
        slot = np.arange(len(pr)) - np.repeat(np.concatenate([[0], np.cumsum(npos)[:-1]]), npos)
        pr_t, pc_t, sl_t = self._t(pr), self._t(pc), self._t(slot)
        known = GT.dense_mask(B, n, self._t(kr), self._t(kc), dev)
        spos = torch.zeros(B, P, dtype=torch.float32, device=dev)
        spos[pr_t, sl_t] = Sblk[pr_t, pc_t]
        # ---- counts
        seg = self.base.unsqueeze(0).expand(B, n)
        if self.e2:
            cr, cc = GT.rows_for(*self.qcell, qs)
            local = GT.dense_mask(B, G.NCELL + 1, self._t(cr), self._t(cc), dev)[:, self.cell]
            gr, gc = GT.rows_for(*self.qcoord, qs)
            dup = GT.dense_mask(B, self.n_coord, self._t(gr), self._t(gc), dev)[:, self.coord]
            seg = seg + 16 * local.long() + 32 * dup.long()
            del local, dup
        keys = seg.masked_fill(known, SENT) * GT.SEG_MUL + GT.ordered_u32(Sblk)
        del seg
        sk = torch.sort(keys, dim=1).values
        del keys
        nseg = NSEG if self.e2 else 1
        g = torch.arange(nseg, device=dev, dtype=torch.int64) * GT.SEG_MUL
        lo = (g.view(1, 1, nseg) + GT.ordered_u32(spos).unsqueeze(2)).reshape(B, P * nseg).contiguous()
        lt = torch.searchsorted(sk, lo).view(B, P, nseg)
        le = torch.searchsorted(sk, lo + 1).view(B, P, nseg)
        bnd = torch.searchsorted(sk, (torch.arange(nseg + 1, device=dev, dtype=torch.int64) * GT.SEG_MUL)
                                 .unsqueeze(0).expand(B, nseg + 1).contiguous())
        del sk, lo
        above = bnd[:, 1:].unsqueeze(1) - le
        ties = le - lt
        nn = bnd[:, 1:] - bnd[:, :-1]
        sel = (pr_t, sl_t)
        out = {'q': np.asarray(qs)[pr].astype(np.int32), 'item': pc.astype(np.int64),
               'score': spos[sel].cpu().numpy()}
        if self.e2:
            A6, T6 = above.view(B, P, 2, 2, 2, 8), ties.view(B, P, 2, 2, 2, 8)   # dup, local, region, bin
            N5 = nn.view(B, 2, 2, 2, 8)
            parts = {'main': (A6.sum((2, 3, 5)), T6.sum((2, 3, 5)), N5.sum((1, 2, 4))),
                     's1': (A6[:, :, :, 1].sum((2, 4)), T6[:, :, :, 1].sum((2, 4)), N5[:, :, 1].sum((1, 3))),
                     's3': (A6[:, :, 0].sum((2, 4)), T6[:, :, 0].sum((2, 4)), N5[:, 0].sum((1, 3))),
                     's2': (A6.sum((2, 3)), T6.sum((2, 3)), N5.sum((1, 2)))}
        else:
            z = torch.zeros_like(above)
            parts = {'main': (torch.cat([above, z], 2), torch.cat([ties, z], 2),
                              torch.cat([nn, torch.zeros_like(nn)], 1))}
        for name, (a_, t_, n_) in parts.items():
            out[name + '_above'] = a_[sel].cpu().numpy().astype(np.int32)
            out[name + '_ties'] = t_[sel].cpu().numpy().astype(np.int32)
            out[name + '_n'] = n_[pr_t].cpu().numpy().astype(np.int32)
        del above, ties, nn, lt, le, bnd
        # ---- top-20 over O and over C
        excl = known & ~GT.dense_mask(B, n, pr_t, pc_t, dev)
        del known
        topO = self.o_cols[GT.topk_tiekey(Sblk[:, self.o_cols], self.key[self.o_cols], excl[:, self.o_cols])]
        topC = GT.topk_tiekey(Sblk, self.key, excl) if self.e2 else topO
        out['topO'] = topO.cpu().numpy()
        out['topC'] = topC.cpu().numpy()
        out['qs'] = np.asarray(qs, dtype=np.int64)
        return out

    def run(self, score_fn, qs_all, block, brute=False):
        parts, bparts = [], []
        for a in range(0, len(qs_all), block):
            qs = qs_all[a:a + block]
            Sblk = score_fn(qs)
            parts.append(self.block(qs, Sblk))
            if brute:
                bparts.append(self.brute(qs, Sblk.cpu().numpy()))
            del Sblk
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        if brute:
            return cat, {k: np.concatenate([p[k] for p in bparts]) for k in bparts[0]}
        return cat

    def brute(self, qs, Snp):
        """The same counts and lists by direct comparison over every item (numpy)."""
        S, n = self.S, self.n
        names = ['main', 's1', 's3', 's2'] if self.e2 else ['main']
        res = {k: [] for k in ['q', 'item', 'score', 'topO', 'topC', 'qs', 'C_above', 'C_ties', 'C_n']
               + [m + s for m in names for s in ('_above', '_ties', '_n')]}
        regO = self.region_np == 0
        for r, q in enumerate(qs):
            s = Snp[r] + np.float32(0.0)
            known = np.zeros(n, dtype=bool)
            known[S['known'][1][S['known'][0][q]:S['known'][0][q + 1]]] = True
            pos = S['test'][1][S['test'][0][q]:S['test'][0][q + 1]]
            cand = ~known
            sub = {'main': (cand & regO, cand & ~regO)}
            if self.e2:
                lut = np.zeros(G.NCELL + 1, dtype=bool)
                lut[self.qcell[1][self.qcell[0][q]:self.qcell[0][q + 1]]] = True
                local = lut[self.cell_np]
                lut = np.zeros(self.n_coord, dtype=bool)
                lut[self.qcoord[1][self.qcoord[0][q]:self.qcoord[0][q + 1]]] = True
                dup = lut[self.coord_np]
                sub['s1'] = (cand & regO & local, cand & ~regO & local)
                sub['s3'] = (cand & regO & ~dup, cand & ~regO & ~dup)
            for p in pos:
                sp = s[p]
                gt, eq = s > sp, s == sp
                res['q'].append(q)
                res['item'].append(p)
                res['score'].append(sp)
                res['C_above'].append(np.count_nonzero(cand & gt))
                res['C_ties'].append(np.count_nonzero(cand & eq))
                res['C_n'].append(np.count_nonzero(cand))
                for m, (mo, mu) in sub.items():
                    res[m + '_above'].append([np.count_nonzero(mo & gt), np.count_nonzero(mu & gt)])
                    res[m + '_ties'].append([np.count_nonzero(mo & eq), np.count_nonzero(mu & eq)])
                    res[m + '_n'].append([np.count_nonzero(mo), np.count_nonzero(mu)])
                if self.e2:
                    mo, mu = sub['main']
                    res['s2_above'].append([np.bincount(self.bin_np[mo & gt], minlength=8),
                                            np.bincount(self.bin_np[mu & gt], minlength=8)])
                    res['s2_ties'].append([np.bincount(self.bin_np[mo & eq], minlength=8),
                                           np.bincount(self.bin_np[mu & eq], minlength=8)])
                    res['s2_n'].append([np.bincount(self.bin_np[mo], minlength=8),
                                        np.bincount(self.bin_np[mu], minlength=8)])
            ranked = cand.copy()
            ranked[pos] = True
            idx = np.flatnonzero(ranked)
            topC = idx[np.lexsort((self.key_np[idx], -s[idx]))[:G.TOPK]]
            idx = idx[regO[idx]]
            topO = idx[np.lexsort((self.key_np[idx], -s[idx]))[:G.TOPK]]
            res['topO'].append(topO)
            res['topC'].append(topC if self.e2 else topO)
            res['qs'].append(q)
        return {k: np.asarray(v) for k, v in res.items()}


def o_prefix_violations(topO, topC, region):
    """Users whose top-20 over C, restricted to O, is not a prefix of their top-20 over O."""
    bad = 0
    for o, c in zip(topO, topC):
        co = c[region[c] == 0]
        if not np.array_equal(co, o[:len(co)]):
            bad += 1
    return bad


def decomposition_check(got, brute):
    """Exact identity AUC_u(C) = (1 - W_u) AUC_u(O) + W_u AUC_u(U) in integers: O and U from the
    blocked counts, C counted directly over all candidates by the brute force (same row order)."""
    bad, users = 0, 0
    q = got['q']
    if not np.array_equal(q, brute['q']):
        return {'users': 0, 'violations': -1}

    def wins2(n_, a_, t_):
        return int(np.sum(2 * (np.int64(n_) - a_.astype(np.int64) - t_) + t_))
    for u in np.unique(q):
        m = q == u
        nO, nU = (int(x) for x in got['main_n'][m][0])
        nC = int(brute['C_n'][m][0])
        P = int(m.sum())
        wO = wins2(nO, got['main_above'][m][:, 0], got['main_ties'][m][:, 0])
        wU = wins2(nU, got['main_above'][m][:, 1], got['main_ties'][m][:, 1])
        wC = wins2(nC, brute['C_above'][m], brute['C_ties'][m])
        users += 1
        ok = nC == nO + nU and wC == wO + wU
        if ok and nO > 0 and nU > 0:
            lhs = Fraction(wC, 2 * nC * P)
            rhs = Fraction(nO, nC) * Fraction(wO, 2 * nO * P) + Fraction(nU, nC) * Fraction(wU, 2 * nU * P)
            ok = lhs == rhs
        bad += not ok
    return {'users': users, 'violations': bad}


def constructed_ties(sc, dev):
    """Two queries with planted exact ties at rank 20 (one of them -0.0 vs +0.0): the blocked
    top-20 lists must equal the lists ordered by (score desc, tie key asc)."""
    S, n = sc.S, sc.n
    r = G.rng(G.STREAM_CHECKS, 1)
    qs = np.sort(r.choice(S['n_queries'], 2, replace=False))
    rows = []
    for j, q in enumerate(qs):
        known = S['known'][1][S['known'][0][q]:S['known'][0][q + 1]]
        pos = S['test'][1][S['test'][0][q]:S['test'][0][q + 1]]
        free = np.setdiff1d(np.arange(n), known)
        s = np.full(n, -1.0, dtype=np.float32)
        top19 = r.choice(free, 19, replace=False)
        s[top19] = 2.0
        rest = np.setdiff1d(free, top19)
        masked = np.setdiff1d(known, pos)[:1]                     # a known non-positive: never ranked
        group = np.concatenate([r.choice(rest, 8, replace=False), masked, pos[:1]])   # 8 free, 1 masked, 1 positive
        if j == 0:
            s[group] = 1.0
        else:
            s[group] = np.where(np.arange(len(group)) % 2 == 0, np.float32(0.0), np.float32(-0.0))
        s[pos[1:]] = -2.0
        rows.append(s)
    Snp = np.stack(rows)
    got = sc.block(qs, torch.from_numpy(Snp).to(dev))
    want = sc.brute(qs, Snp)
    ok = bool(np.array_equal(got['topC'], want['topC']) and np.array_equal(got['topO'], want['topO']))
    # the planted rank-20 item is the tied, unmasked item with the smallest key
    return {'passed': ok, 'queries': qs.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True)
    ap.add_argument('--kind', required=True, choices=['E1', 'E2'])
    ap.add_argument('--mode', required=True, choices=['full', 'timing', 'brute'])
    ap.add_argument('--model', required=True, choices=['popularity', 'random', 'run'])
    ap.add_argument('--run')
    ap.add_argument('--K', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--block', type=int, default=128)
    ap.add_argument('--users', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    GT.setup_torch()
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()
    T = G.load_target(a.target)
    S = G.build_space(T, a.kind)
    sc = Scorer(T, S, dev)
    src = {'model': a.model}
    if a.model == 'popularity':
        pop = torch.from_numpy(S['train_degree'].astype(np.float32)).to(dev)

        def score_fn(qs):
            return pop.unsqueeze(0).repeat(len(qs), 1)
    else:
        if a.model == 'run':
            ck = torch.load(os.path.join(a.run, 'best.pt'), map_location='cpu', weights_only=False)
            if ck['kind'] != a.kind:
                raise SystemExit('checkpoint of kind %s' % ck['kind'])
            K = ck['K']
            src.update(run=os.path.abspath(a.run), K=K, seed=ck['seed'], epoch=ck['epoch'],
                       best_sha256=G.sha256_file(os.path.join(a.run, 'best.pt')))
        else:
            K = a.K
            src.update(K=K, seed=a.seed, untrained=True)
        model = GT.LightGCN(S['n_users'], S['n_items'], K, src['seed'], device=dev)
        if a.model == 'run':
            with torch.no_grad():
                model.E.copy_(ck['E'].to(dev))
        A = GT.norm_adj(S['n_users'], S['n_items'], S['train_u'], S['train_i'], dev)
        with torch.no_grad():
            Fe = model.final(A).detach()                           # K = 0: final() is the parameter itself
            Ue = Fe[torch.from_numpy(S['q_user']).to(dev)].contiguous()
            Ie = Fe[S['n_users']:].contiguous()
        del A, Fe, model

        def score_fn(qs):
            return Ue[torch.from_numpy(np.asarray(qs, dtype=np.int64)).to(dev)] @ Ie.T
    setup = time.perf_counter() - t0
    info = {'design': 'MEASURED_C_GOWALLA_DESIGN.md Sections 4, 5, 9, 15; fixed 2026-12-08',
            'kind': a.kind, 'mode': a.mode, 'source': src, 'block': a.block,
            'target_files_sha256': T['files_sha256'],
            'code_sha256': G.sha256_files([os.path.abspath(__file__), GT.__file__, G.__file__]),
            'torch': torch.__version__, 'numpy': np.__version__,
            'device': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu', 'setup_seconds': setup}
    Q = S['n_queries']

    if a.mode == 'timing':
        nq = a.users or 2048
        qs = np.sort(G.rng(G.STREAM_TIMING).choice(Q, nq, replace=False))
        sc.run(score_fn, qs[:a.block], a.block)                    # warm-up block, not timed
        if dev.type == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
        t1 = time.perf_counter()
        sc.run(score_fn, qs, a.block)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        sec = time.perf_counter() - t1
        info.update(users=nq, seconds=sec, projected_seconds_all_queries=sec * Q / nq,
                    peak_gpu_gib=torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == 'cuda' else None)
        G.write_json(os.path.join(a.out, 'timing.json'), info)
        print('scoring %s %s: %d users in %.1f s -> %.0f s for %d queries' % (
            a.kind, a.model, nq, sec, info['projected_seconds_all_queries'], Q), flush=True)
        return

    if a.mode == 'brute':
        nq = a.users or 500
        qs = np.sort(G.rng(G.STREAM_CHECKS).choice(Q, nq, replace=False))
        got, want = sc.run(score_fn, qs, a.block, brute=True)
        keys = [k for k in want if k in got and k not in ('qs',)]
        mism = {k: int(np.sum(np.any((np.asarray(got[k]) != np.asarray(want[k])).reshape(len(got[k]), -1), axis=1)))
                for k in keys}
        dec = decomposition_check(got, want)
        pre = o_prefix_violations(got['topO'], got['topC'], sc.region_np)
        tie = constructed_ties(sc, dev)
        ok = all(v == 0 for v in mism.values()) and dec['violations'] == 0 and pre == 0 and tie['passed']
        info.update(users=nq, rows=int(len(got['q'])), mismatching_rows=mism, decomposition=dec,
                    o_prefix_violations=pre, constructed_ties=tie, passed=ok)
        G.write_json(os.path.join(a.out, 'checks.json'), info)
        print('scorer checks %s %s: %s %s' % (a.kind, a.model, 'PASS' if ok else 'FAIL',
                                             json.dumps({'mismatch': mism, 'decomposition': dec,
                                                         'prefix': pre, 'ties': tie['passed']})), flush=True)
        sys.exit(0 if ok else 1)

    # full
    t1 = time.perf_counter()
    res = sc.run(score_fn, np.arange(Q), a.block)
    sec = time.perf_counter() - t1
    pre = o_prefix_violations(res['topO'], res['topC'], sc.region_np)
    rO, nO, _ = G.topk_metrics(res['topO'], *S['test'])
    rC, nC, _ = G.topk_metrics(res['topC'], *S['test'])
    first = np.r_[True, res['q'][1:] != res['q'][:-1]]
    n_main = res['main_n'][first]
    W = n_main[:, 1] / n_main.sum(1)
    w_expect = T['summary']['queries']['W_q']['mean'] if a.kind == 'E2' else 0.0
    checks = {'o_prefix_violations': pre, 'recall_C_gt_O': int(np.sum(rC > rO)), 'ndcg_C_gt_O': int(np.sum(nC > nO)),
              'W_mean_matches_build': bool(abs(W.mean() - w_expect) < 1e-12)}
    np.savez_compressed(os.path.join(a.out, 'counts.npz'), q=res['q'], loc=S['item_loc'][res['item']].astype(np.int32),
                        score=res['score'], **{k: v for k, v in res.items()
                                               if k.endswith(('_above', '_ties', '_n'))})
    np.savez_compressed(os.path.join(a.out, 'topk.npz'), q=res['qs'].astype(np.int32),
                        topO_loc=S['item_loc'][res['topO']].astype(np.int32),
                        topC_loc=S['item_loc'][res['topC']].astype(np.int32),
                        recall_O=rO, ndcg_O=nO, recall_C=rC, ndcg_C=nC,
                        u_in_topC=(sc.region_np[res['topC']] == 1).sum(1).astype(np.int16))
    info.update(users=Q, rows=int(len(res['q'])), seconds=sec, checks=checks,
                passed=pre == 0 and checks['recall_C_gt_O'] == 0 and checks['ndcg_C_gt_O'] == 0
                and checks['W_mean_matches_build'],
                files_sha256={f: G.sha256_file(os.path.join(a.out, f)) for f in ('counts.npz', 'topk.npz')})
    G.write_json(os.path.join(a.out, 'meta.json'), info)
    print('scored %s %s: %d rows in %.0f s; checks %s' % (a.kind, a.model, len(res['q']), sec,
                                                         'PASS' if info['passed'] else 'FAIL'), flush=True)
    sys.exit(0 if info['passed'] else 1)


if __name__ == '__main__':
    main()
