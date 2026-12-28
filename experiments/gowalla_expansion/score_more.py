"""Score SimpleX and BSPM-EM on the declared target (GOWALLA_EXPANSION_DESIGN.md).

The scorer is that of the other models: scripts/score_gowalla.py, imported unchanged, with its counts over O and U
on all candidates, in S1, S2 and S3, and its top-20 lists. This program gives it the scores of the new models and
writes the same files. For E2 it also counts the nearby candidates (S1) by region and exact training degree (1 to
99, and 100 or more), as scripts/count_gowalla_local.py did for the other models, for the two degree-matched local
estimands of GOWALLA_POSTHOC_20261211.md.

modes
  full    all 29,858 queries: counts.npz, topk.npz, meta.json and, for E2, class_counts.npz
  brute   a random subset (--users, default 200): the blocked counts and lists equal direct comparison over all
          items, the integer decomposition holds, the ranking over C restricted to O is the ranking over O, and the
          counts by degree equal direct ones; writes checks.json, no metric

usage: python -I score_more.py --target DIR --kind E1|E2 --mode full|brute --model simplex|bspm --run DIR --out DIR
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'scripts')]
import gowalla_common as G  # noqa: E402
import gowalla_torch as GT  # noqa: E402
import more_models as M  # noqa: E402
import score_gowalla as SG  # noqa: E402

DESIGN = 'GOWALLA_EXPANSION_DESIGN.md'
NC = 100                                        # degree classes, as in count_gowalla_local.py


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_scores(model, run, T, S, dev):
    """(score function of the scorer, source record) of a finished run."""
    meta = read_json(os.path.join(run, 'meta.json'))
    if meta['model'] != model or meta['kind'] != S['kind'] or meta['target_files_sha256'] != T['files_sha256']:
        raise SystemExit('%s holds another run' % run)
    if model == 'simplex':
        path = os.path.join(run, 'best.pt')
        sha, ck = G.sha256_file(path), torch.load(path, map_location='cpu', weights_only=False)
        if sha != meta['best_sha256'] or ck['epoch'] != meta['best_epoch'] or ck['kind'] != S['kind']:
            raise SystemExit('best.pt is not the checkpoint of meta.json')
        net = M.SimpleX(S['n_users'], S['n_items'], *G.csr(S['train_u'], S['train_i'], S['n_users']), 0, dev, ck['config'])
        net.load(ck['P'])
        users, items = net.ranking_vectors(torch.from_numpy(S['q_user']).to(dev))
        del net

        def score(qs):
            return users[torch.from_numpy(np.asarray(qs, dtype=np.int64)).to(dev)] @ items.T
        return score, {'model': 'simplex', 'seed': ck['seed'], 'epoch': ck['epoch'], 'best_sha256': sha}
    path = os.path.join(run, 'factors.npy')
    sha = G.sha256_file(path)
    if sha != meta['factors_sha256']:
        raise SystemExit('factors.npy is not the file of meta.json')
    B = M.BSPM(S['train_u'], S['train_i'], S['n_users'], S['n_items'], dev)
    U = torch.from_numpy(np.load(path, allow_pickle=False)).to(dev)
    return (lambda qs: B.scores(S['q_user'][np.asarray(qs)], U)), {'model': 'bspm', 'factors_sha256': sha}


class ByDegree:
    """Counts of the nearby candidates by region and exact degree class, from the score matrix of a block."""

    def __init__(self, scorer, S):
        self.sc, self.S = scorer, S
        self.seg_np = S['region'].astype(np.int64) * NC + np.minimum(S['train_degree'], NC) - 1
        self.seg = torch.from_numpy(self.seg_np).to(scorer.dev)

    def block(self, qs, scores):
        """n, above and ties (queries x 2 x NC), summed over the positives of each query."""
        S, sc, dev, B = self.S, self.sc, self.sc.dev, len(qs)
        k = 2 * NC
        r, c = GT.rows_for(*sc.qcell, qs)
        near = GT.dense_mask(B, G.NCELL + 1, sc._t(r), sc._t(c), dev)[:, sc.cell]
        r, c = GT.rows_for(*S['known'], qs)
        near[sc._t(r), sc._t(c)] = False
        r, c = torch.nonzero(near, as_tuple=True)
        keys = torch.sort((r * k + self.seg[c]) * GT.SEG_MUL + GT.ordered_u32(scores[r, c] + 0.0)).values
        del near
        edge = torch.searchsorted(keys, torch.arange(B * k + 1, device=dev) * GT.SEG_MUL)
        r, c = (sc._t(x) for x in GT.rows_for(*S['test'], qs))
        seg = (r * k).unsqueeze(1) + torch.arange(k, device=dev)
        lo = seg * GT.SEG_MUL + GT.ordered_u32(scores[r, c] + 0.0).unsqueeze(1)
        upto = torch.searchsorted(keys, lo + 1)
        zero = torch.zeros(B, k, dtype=torch.int64, device=dev)
        above, ties = zero.index_add(0, r, edge[seg + 1] - upto), zero.index_add(0, r, upto - torch.searchsorted(keys, lo))
        return [x.view(B, 2, NC).cpu().numpy() for x in (edge[1:] - edge[:-1], above, ties)]

    def brute(self, qs, scores):
        """The same by direct comparison (numpy)."""
        S, sc = self.S, self.sc
        out = np.zeros((3, len(qs), 2 * NC), dtype=np.int64)
        for r, q in enumerate(qs):
            s = scores[r] + np.float32(0.0)
            lut = np.zeros(G.NCELL + 1, dtype=bool)
            lut[sc.qcell[1][sc.qcell[0][q]:sc.qcell[0][q + 1]]] = True
            near = lut[sc.cell_np]
            near[S['known'][1][S['known'][0][q]:S['known'][0][q + 1]]] = False
            seg, x = self.seg_np[near], s[near]
            out[0, r] = np.bincount(seg, minlength=2 * NC)
            for p in S['test'][1][S['test'][0][q]:S['test'][0][q + 1]]:
                out[1, r] += np.bincount(seg[x > s[p]], minlength=2 * NC)
                out[2, r] += np.bincount(seg[x == s[p]], minlength=2 * NC)
        return [x.reshape(len(qs), 2, NC) for x in out]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True)
    ap.add_argument('--kind', required=True, choices=['E1', 'E2'])
    ap.add_argument('--mode', required=True, choices=['full', 'brute'])
    ap.add_argument('--model', required=True, choices=['simplex', 'bspm'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--block', type=int, default=128)
    ap.add_argument('--users', type=int, default=200)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    GT.setup_torch()
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()
    T = G.load_target(a.target)
    S = G.build_space(T, a.kind)
    e2, Q = a.kind == 'E2', S['n_queries']
    sc = SG.Scorer(T, S, dev)
    score, src = load_scores(a.model, a.run, T, S, dev)
    by = ByDegree(sc, S) if e2 else None
    degree, direct = [], []

    def score_and_count(qs):
        """Scores of one block for the scorer; the counts by degree are taken from the same matrix."""
        X = score(qs)
        if by:
            degree.append(by.block(qs, X))
            if a.mode == 'brute':
                direct.append(by.brute(qs, X.cpu().numpy()))
        return X
    info = {'design': DESIGN, 'kind': a.kind, 'mode': a.mode, 'source': src, 'block': a.block,
            'target_files_sha256': T['files_sha256'],
            'code_sha256': G.sha256_files([os.path.abspath(__file__), M.__file__, SG.__file__, GT.__file__, G.__file__]),
            'torch': torch.__version__, 'numpy': np.__version__,
            'device': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu', 'setup_seconds': time.perf_counter() - t0}

    if a.mode == 'brute':
        qs = np.sort(G.rng(G.STREAM_CHECKS).choice(Q, min(Q, a.users), replace=False))
        got, want = sc.run(score_and_count, qs, a.block, brute=True)
        differ = {k: int((np.asarray(got[k]) != np.asarray(want[k])).reshape(len(got[k]), -1).any(1).sum())
                  for k in want if k in got and k != 'qs'}
        if by:
            for name, x, y in zip(('n', 'above', 'ties'), zip(*degree), zip(*direct)):
                differ['by_degree_' + name] = int((np.concatenate(x) != np.concatenate(y)).any((1, 2)).sum())
        parts = SG.decomposition_check(got, want)
        prefix = SG.o_prefix_violations(got['topO'], got['topC'], sc.region_np)
        good = not any(differ.values()) and parts['violations'] == 0 and prefix == 0
        info.update(users=len(qs), rows=len(got['q']), rows_that_differ=differ, decomposition=parts, o_prefix_violations=prefix,
                    passed=good)
        G.write_json(os.path.join(a.out, 'checks.json'), info)
        print('scorer checks %s %s: %s %s' % (a.kind, a.model, 'PASS' if good else 'FAIL', json.dumps(differ)), flush=True)
        sys.exit(0 if good else 1)

    if os.path.exists(os.path.join(a.out, 'meta.json')):
        print('scored before, nothing to do', flush=True)
        return
    t1 = time.perf_counter()
    res = sc.run(score_and_count, np.arange(Q), a.block)
    prefix = SG.o_prefix_violations(res['topO'], res['topC'], sc.region_np)
    rO, nO, _ = G.topk_metrics(res['topO'], *S['test'])
    rC, nC, _ = G.topk_metrics(res['topC'], *S['test'])
    first = np.r_[True, res['q'][1:] != res['q'][:-1]]
    n = res['main_n'][first]
    W = T['summary']['queries']['W_q']['mean'] if e2 else 0.0
    checks = {'o_prefix_violations': prefix, 'recall_C_gt_O': int((rC > rO).sum()), 'ndcg_C_gt_O': int((nC > nO).sum()),
              'W_mean_matches_build': bool(abs((n[:, 1] / n.sum(1)).mean() - W) < 1e-12)}
    good = prefix == 0 and checks['recall_C_gt_O'] == 0 and checks['ndcg_C_gt_O'] == 0 and checks['W_mean_matches_build']
    np.savez_compressed(os.path.join(a.out, 'counts.npz'), q=res['q'], loc=S['item_loc'][res['item']].astype(np.int32),
                        score=res['score'], **{k: v for k, v in res.items() if k.endswith(('_above', '_ties', '_n'))})
    np.savez_compressed(os.path.join(a.out, 'topk.npz'), q=res['qs'].astype(np.int32),
                        topO_loc=S['item_loc'][res['topO']].astype(np.int32), topC_loc=S['item_loc'][res['topC']].astype(np.int32),
                        recall_O=rO, ndcg_O=nO, recall_C=rC, ndcg_C=nC,
                        u_in_topC=(sc.region_np[res['topC']] == 1).sum(1).astype(np.int16))
    files = ['counts.npz', 'topk.npz']
    if by:
        near, above, ties = (np.concatenate(x) for x in zip(*degree))
        starts = np.flatnonzero(first)
        same = (np.array_equal(near.sum(2), res['s1_n'][first]) and
                np.array_equal(above.sum(2), np.add.reduceat(res['s1_above'].astype(np.int64), starts, axis=0)) and
                np.array_equal(ties.sum(2), np.add.reduceat(res['s1_ties'].astype(np.int64), starts, axis=0)))
        checks['degree_classes_add_up_to_S1'] = bool(same)
        good = good and same
        np.savez_compressed(os.path.join(a.out, 'class_counts.npz'), above=above.astype(np.int32), ties=ties.astype(np.int32))
        files.append('class_counts.npz')
        info.update(classes=NC, n_sha256=hashlib.sha256(near.astype(np.int32).tobytes()).hexdigest())
    info.update(users=Q, rows=int(len(res['q'])), seconds=time.perf_counter() - t1, checks=checks, passed=bool(good),
                files_sha256={f: G.sha256_file(os.path.join(a.out, f)) for f in files})
    G.write_json(os.path.join(a.out, 'meta.json' if good else 'failed.json'), info)
    print('scored %s %s: %d rows in %.0f s; checks %s' % (a.kind, a.model, len(res['q']), info['seconds'], 'PASS' if good else
                                                         'FAIL ' + json.dumps(checks)), flush=True)
    sys.exit(0 if good else 1)


if __name__ == '__main__':
    main()
