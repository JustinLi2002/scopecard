"""Factors of BSPM-EM on Gowalla (GOWALLA_EXPANSION_DESIGN.md). The method has no training and no seed.

Finds the first 448 left singular vectors of the normalised training matrix of the gate, E1 or E2, as the largest
eigenpairs of N N^T, and writes them to factors.npy (users x 448, float64). Scoring needs nothing else.

One rule beyond the official code. A connected component of the training graph always has the singular value 1. The
release graph is connected, but the target graph has thousands of small components beside the one that holds every
query user and every location of O. The first 448 singular vectors of the whole matrix would then be an arbitrary
choice among vectors of value 1. The factors are therefore taken on the component with the queries, which on a
connected graph is the official definition. That all query users and all of O lie in one component is checked.

Checks: the residual of every pair, orthogonality, and that no larger eigenvalue was missed (a second start,
kept orthogonal to the pairs found). The relative gap after the 448th eigenvalue is recorded.
For the gate, Recall@20 and NDCG@20 on the release test file, over all items with the training items masked.

usage: python -I fit_bspm.py --target DIR --kind gate|E1|E2 --out DIR
"""
import argparse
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

DESIGN = 'GOWALLA_EXPANSION_DESIGN.md'
TOLERANCE = 1e-10


def fit(S, k, device, tol=TOLERANCE, step=500, max_basis=12000):
    """(BSPM, U, record) for the training set of S."""
    B = M.BSPM(S['train_u'], S['train_i'], S['n_users'], S['n_items'], device)
    lu, li = M.components(S['train_u'], S['train_i'], S['n_users'], S['n_items'])
    home = np.unique(np.concatenate([lu[S['q_user']], li[S['o_items']]]))
    if len(home) != 1:
        raise SystemExit('the queries and O lie in %d components' % len(home))
    inside = torch.from_numpy(lu == home[0]).to(B.dev)
    g = torch.Generator().manual_seed(20261222)

    def start():
        return torch.randn(S['n_users'], dtype=torch.float64, generator=g).to(B.dev) * inside
    val, X, res, m = M.lanczos(B.G, start(), k + 1, tol, B.dev, step, max_basis)
    rest, _, _, m2 = M.lanczos(B.G, start(), 1, 1e-6, B.dev, step, max_basis, deflate=X)
    eye = torch.eye(k + 1, dtype=torch.float64, device=B.dev)
    record = {'components': int(len(np.unique(lu))), 'users_outside': int((lu != home[0]).sum()),
              'items_outside': int((li != home[0]).sum()), 'item_classes': B.n_classes, 'pairs_of_classes': B.nnz,
              'eigenvalues': val.tolist(), 'relative_gap': float((val[k - 1] - val[k]) / val[k - 1]),
              'largest_residual': float(res.max()), 'orthogonality': float((X.T @ X - eye).abs().max()),
              'largest_remaining_eigenvalue': float(rest[0]), 'basis': [m, m2]}
    if record['orthogonality'] > 1e-10 or record['largest_remaining_eigenvalue'] > float(val[k]) + 1e-8:
        raise SystemExit('the factors are not the largest ones: %s' % {k_: v for k_, v in record.items() if k_ != 'eigenvalues'})
    if record['relative_gap'] < 1e-8:
        raise SystemExit('no gap after eigenvalue %d' % k)
    return B, X[:, :k].contiguous(), record


def release_test(T, S, B, U, block=256):
    """Recall@20 and NDCG@20 of every query on the release test pairs (space of the gate)."""
    Q, key = S['n_queries'], torch.from_numpy(G.tie_key(T['n_locs'])[S['item_loc']]).to(B.dev)
    top = np.zeros((Q, G.TOPK), dtype=np.int64)
    for a in range(0, Q, block):
        qs = np.arange(a, min(Q, a + block))
        r, c = GT.rows_for(*S['train_known'], qs)
        seen = GT.dense_mask(len(qs), S['n_items'], torch.from_numpy(r).to(B.dev), torch.from_numpy(c).to(B.dev), B.dev)
        top[qs] = GT.topk_tiekey(B.scores(S['q_user'][qs], U), key, seen).cpu().numpy()
    recall, ndcg, _ = G.topk_metrics(top, *S['test'])
    return float(recall.mean()), float(ndcg.mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True)
    ap.add_argument('--kind', required=True, choices=['gate', 'E1', 'E2'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--factors', type=int, default=M.BSPM_EM['factor_dim'], help='tests only')
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, 'meta.json')):
        print('finished before, nothing to do', flush=True)
        return
    GT.setup_torch()
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()
    T = G.load_target(a.target)
    S = G.build_space(T, a.kind)
    B, U, record = fit(S, a.factors, dev)
    path = os.path.join(a.out, 'factors.npy')
    np.save(path, U.cpu().numpy(), allow_pickle=False)
    info = {'design': DESIGN, 'model': 'bspm', 'kind': a.kind, 'config': dict(M.BSPM_EM, factor_dim=a.factors),
            'n_users': S['n_users'], 'n_items': S['n_items'], 'train_pairs': int(len(S['train_u'])),
            'target_files_sha256': T['files_sha256'], 'factors_sha256': G.sha256_file(path),
            'code_sha256': G.sha256_files([os.path.abspath(__file__), M.__file__, GT.__file__, G.__file__]),
            'torch': torch.__version__, 'numpy': np.__version__,
            'device': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu', **record}
    info['fit_seconds'] = time.perf_counter() - t0
    if a.kind == 'gate':
        info['gate_recall20'], info['gate_ndcg20'] = release_test(T, S, B, U)
        print('gate: test recall@20 %.6f ndcg@20 %.6f' % (info['gate_recall20'], info['gate_ndcg20']), flush=True)
    info['seconds'] = time.perf_counter() - t0
    G.write_json(os.path.join(a.out, 'meta.json'), info)
    print('bspm %s: %d components, %d item classes, eigenvalue %d = %.6f, relative gap %.1e, residual %.1e, basis %s, %.0f s' % (
        a.kind, record['components'], record['item_classes'], a.factors, record['eigenvalues'][a.factors - 1],
        record['relative_gap'], record['largest_residual'], record['basis'], info['seconds']), flush=True)


if __name__ == '__main__':
    main()
