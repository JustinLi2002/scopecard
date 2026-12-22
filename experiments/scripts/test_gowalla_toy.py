"""Toy-graph tests of the Gowalla measured-c code (design Section 10: laptop, CPU only).

Writes a small synthetic target in a temporary directory with the file layout of
build_gowalla_target.py (80 users, 500 locations; the release rectangle is R induced on its
entities, as in Gowalla), then checks on CPU:
  1. ordered_u32 preserves order and maps -0.0 and +0.0 together after + 0.0
  2. topk_tiekey equals numpy lexsort (score desc, key asc) under heavy ties and exclusions
  3. topk_metrics equals the official evaluator's Recall and NDCG definitions
  4. norm_adj equals dense D^-1/2 A D^-1/2; SymSpMM's gradient equals dense autograd; K = 0
     gives the layer-0 embeddings; the loss equals its formula
  5. the sampler: distinct users, training positives, non-training negatives, the batch
     count, and identical batches for the same (seed, epoch)
  6. the scorer's blocked counts and lists equal the brute force (E1, E2; popularity,
     scores with many exact ties and -0.0, untrained LightGCN); the integer decomposition;
     the O-prefix property; the constructed ties
  7. the trainer runs the gate and E1 and E2 with K = 0, 2 and 3 end to end; a run stopped after
     epoch 25 and resumed ends with the same embeddings as an uninterrupted run
  8. the scorer's full mode: its AUCs equal a direct computation; its checks pass, also for the
     selected checkpoint of every trained E1 and E2 run of part 7
  9. for each of these runs, the trainer's validation Recall@20 and NDCG@20 (which select the
     checkpoint) and the scorer's values over O equal a computation straight from the pairs,
     with the ranking sorted in Python and no shared index mapping
usage: python -I test_gowalla_toy.py     (numpy and torch, CPU; one to two minutes)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gowalla_common as G  # noqa: E402
import gowalla_torch as GT  # noqa: E402
import score_gowalla as SG  # noqa: E402

FAILS = []
RUNS = tuple((kind, K) for kind in ('E1', 'E2') for K in (0, 2, 3))      # the learned models of both experiments


def ok(name, cond, detail=''):
    print('%-64s %s %s' % (name, 'ok' if cond else 'FAIL', detail), flush=True)
    if not cond:
        FAILS.append(name)


def make_toy_target(d, seed=7):
    r = np.random.default_rng(seed)
    n_users, n_locs = 80, 500
    rel_u = np.sort(r.choice(n_users, 30, replace=False))
    rel_l = np.sort(r.choice(n_locs, 150, replace=False))
    user_rel = np.full(n_users, -1, dtype=np.int32)
    user_rel[rel_u] = r.permutation(len(rel_u))          # release ids in another order than target ids
    loc_rel = np.full(n_locs, -1, dtype=np.int32)
    loc_rel[rel_l] = r.permutation(len(rel_l))
    U_locs = np.setdiff1d(np.arange(n_locs), rel_l)
    pairs = {}
    for u in rel_u:                                          # the release rectangle
        items = r.choice(rel_l, 12, replace=False)
        for j, l in enumerate(items):
            pairs[(u, l)] = G.ROLE_TEST if j < 3 else (G.ROLE_VALID if j == 3 else G.ROLE_TRAIN)
        for l in r.choice(U_locs, 4, replace=False):         # release users' U pairs are extra
            pairs[(u, l)] = G.ROLE_EXTRA
    for l in rel_l:                                          # every release item gets a training pair
        if not any(pairs.get((u, l)) == G.ROLE_TRAIN for u in rel_u):
            u = r.choice(rel_u)
            pairs[(u, l)] = G.ROLE_TRAIN
    others = np.setdiff1d(np.arange(n_users), rel_u)
    for u in others:                                         # non-release users: extra pairs anywhere
        for l in r.choice(n_locs, 6, replace=False):
            pairs[(u, l)] = G.ROLE_EXTRA
    for l in range(n_locs):                                  # every location gets an E2 training pair
        if not any((u, l) in pairs and pairs[(u, l)] in (G.ROLE_TRAIN, G.ROLE_EXTRA) for u in range(n_users)):
            pairs[(int(r.choice(others)), l)] = G.ROLE_EXTRA
    keys = sorted(pairs)
    pu = np.array([k[0] for k in keys], dtype=np.int32)
    pl = np.array([k[1] for k in keys], dtype=np.int32)
    role = np.array([pairs[k] for k in keys], dtype=np.int8)
    pts = np.stack([10 + 3 * r.random(60), 20 + 3 * r.random(60)], 1)
    pick = r.integers(0, 60, n_locs)
    lat, lon = pts[pick, 0].copy(), pts[pick, 1].copy()
    lat[:5], lon[:5] = 0.0, 0.0                              # invalid coordinates
    lat[5] = 95.0
    valid = G.coord_valid(lat, lon)
    order = np.lexsort((lon, lat))
    new = np.r_[True, (lat[order][1:] != lat[order][:-1]) | (lon[order][1:] != lon[order][:-1])]
    coordid = np.empty(n_locs, dtype=np.int32)
    coordid[order] = np.cumsum(new) - 1
    query_target = np.empty(len(rel_u), dtype=np.int64)
    query_target[user_rel[rel_u]] = rel_u
    arrays = {'user_snap': np.arange(n_users, dtype=np.int64) * 3 + 1, 'loc_snap': np.arange(n_locs, dtype=np.int64) * 5 + 2,
              'loc_lat': lat, 'loc_lon': lon, 'loc_ncoord': np.ones(n_locs, dtype=np.int32), 'loc_valid': valid,
              'loc_cell': G.cell_of(lat, lon, valid), 'loc_coordid': coordid, 'loc_rel': loc_rel, 'user_rel': user_rel,
              'query_target': query_target, 'query_home_cell': np.full(len(rel_u), -1, dtype=np.int64),
              'pair_user': pu, 'pair_loc': pl, 'pair_role': role}
    for k in G.TARGET_ARRAYS:
        G.save_array(d, k, arrays[k])
    R_u = np.bincount(pu, minlength=n_users)
    RU_u = np.bincount(pu[loc_rel[pl] < 0], minlength=n_users)
    nU = int((loc_rel < 0).sum())
    W = (nU - RU_u[query_target]) / (n_locs - R_u[query_target])
    G.write_json(os.path.join(d, 'summary.json'), {'queries': {'W_q': {'mean': float(W.mean())}}, 'toy': True})
    with open(os.path.join(d, 'target_files.sha256'), 'w', newline='\n') as f:
        for name in sorted([k + '.npy' for k in G.TARGET_ARRAYS] + ['summary.json']):
            f.write('%s  %s\n' % (G.sha256_file(os.path.join(d, name)), name))
    return G.load_target(d)


def test_ordered():
    r = np.random.default_rng(1)
    x = np.concatenate([r.standard_normal(2000).astype(np.float32) * 10.0 ** r.integers(-40, 30, 2000),
                        np.array([0.0, -0.0, np.inf, -np.inf, 1e-45, -1e-45, 3.4e38, -3.4e38], dtype=np.float32)])
    x = x.astype(np.float32)
    o = GT.ordered_u32(torch.from_numpy(x) + 0.0).numpy()
    i, j = r.integers(0, len(x), 20000), r.integers(0, len(x), 20000)
    ok('1 ordered_u32 preserves order and ties', np.array_equal(np.sign(o[i] - o[j]), np.sign((x[i] > x[j]).astype(int)
                                                                                                - (x[i] < x[j]).astype(int))))
    ok('1 ordered_u32 range', o.min() >= 0 and o.max() < 2**32)


def test_topk():
    r = np.random.default_rng(2)
    good = True
    for _ in range(20):
        B, n = 6, 80
        S = (r.integers(0, 4, (B, n)) - 1).astype(np.float32) * 0.5
        S[r.random((B, n)) < 0.1] = -0.0
        key = r.permutation(n)
        excl = r.random((B, n)) < 0.2
        got = GT.topk_tiekey(torch.from_numpy(S), torch.from_numpy(key), torch.from_numpy(excl), k=20).numpy()
        for b in range(B):
            idx = np.flatnonzero(~excl[b])
            want = idx[np.lexsort((key[idx], -(S[b, idx] + np.float32(0.0))))][:20]
            good &= np.array_equal(got[b], want)
    ok('2 topk_tiekey equals lexsort under ties, -0.0 and exclusions', good)


def official_recall_ndcg(rank, gt):
    """Recall@k and NDCG@k at k = len(rank) as the official evaluator defines them."""
    hits = np.array([1.0 if it in gt else 0.0 for it in rank])
    recall = hits.sum() / len(gt)
    idcg_len = min(len(gt), len(rank))
    idcg = np.sum(1.0 / np.log2(np.arange(2, idcg_len + 2)))
    dcg = np.sum(hits / np.log2(np.arange(2, len(rank) + 2)))
    return recall, dcg / idcg


def test_metrics():
    r = np.random.default_rng(3)
    Q, n = 40, 60
    top = np.stack([r.choice(n, 20, replace=False) for _ in range(Q)])
    pos = [r.choice(n, int(r.integers(1, 30)), replace=False) for _ in range(Q)]
    indptr = np.concatenate([[0], np.cumsum([len(p) for p in pos])])
    rec, nd, _ = G.topk_metrics(top, indptr, np.concatenate(pos))
    want = np.array([official_recall_ndcg(top[q], set(pos[q].tolist())) for q in range(Q)])
    ok('3 topk_metrics equals the official definitions', np.allclose(rec, want[:, 0]) and np.allclose(nd, want[:, 1]))


def test_model(T):
    S = G.build_space(T, 'E2')
    nu, ni = S['n_users'], S['n_items']
    A = GT.norm_adj(nu, ni, S['train_u'], S['train_i'], 'cpu')
    D = A.to_dense().double()
    M = torch.zeros(nu + ni, nu + ni, dtype=torch.float64)
    tu, ti = torch.from_numpy(S['train_u']), torch.from_numpy(S['train_i']) + nu
    M[tu, ti] = 1.0
    M[ti, tu] = 1.0
    deg = M.sum(1)
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    ok('4 norm_adj = D^-1/2 A D^-1/2, symmetric', torch.allclose(D, dinv[:, None] * M * dinv[None, :], atol=1e-6)
       and torch.allclose(D, D.T))
    X = torch.randn(nu + ni, 4, dtype=torch.float32, requires_grad=True)
    Wt = torch.randn(nu + ni, 4)
    (GT.SymSpMM.apply(A, X) * Wt).sum().backward()
    X2 = X.detach().clone().requires_grad_(True)
    ((D.float() @ X2) * Wt).sum().backward()
    ok('4 SymSpMM gradient equals dense autograd', torch.allclose(X.grad, X2.grad, atol=1e-5))
    m0 = GT.LightGCN(nu, ni, 0, 5)
    ok('4 K = 0 returns layer 0', torch.equal(m0.final(A), m0.E))
    m3 = GT.LightGCN(nu, ni, 3, 5)
    u, p, n = torch.tensor([0, 3, 5]), torch.tensor([1, 2, 7]), torch.tensor([4, 9, 11])
    loss, mf, emb = m3.loss(A, u, p, n, 2048, 1e-4)
    Fe = m3.E
    acc, Xk = Fe, Fe
    for _ in range(3):
        Xk = D.float() @ Xk
        acc = acc + Xk
    Fe = acc / 4
    s = (Fe[u] * Fe[nu + p]).sum(1) - (Fe[u] * Fe[nu + n]).sum(1)
    want = torch.nn.functional.softplus(-s).mean() + 1e-4 * 0.5 * (
        m3.E[u].pow(2).sum() + m3.E[nu + p].pow(2).sum() + m3.E[nu + n].pow(2).sum()) / 2048
    ok('4 loss equals its formula', torch.allclose(loss, want, atol=1e-6))
    g1 = GT.LightGCN(nu, ni, 3, 5).E.detach()
    ok('4 initialisation keyed by the seed, sd 0.01', torch.equal(g1, m3.E.detach()) and abs(float(g1.std()) - 0.01) < 2e-3)


def test_sampler(T):
    S = G.build_space(T, 'E2')
    sm = GT.Sampler(S['n_users'], S['n_items'], S['train_u'], S['train_i'], 16, 0)
    tr = set(zip(S['train_u'].tolist(), S['train_i'].tolist()))
    good = sm.n_batch == len(S['train_u']) // 16 + 1
    b1 = list(sm.batches(3))
    b2 = list(sm.batches(3))
    for (u, p, n), (u2, p2, n2) in zip(b1, b2):
        good &= len(set(u.tolist())) == len(u) == 16
        good &= all((a, b) in tr for a, b in zip(u.tolist(), p.tolist()))
        good &= all((a, b) not in tr for a, b in zip(u.tolist(), n.tolist()))
        good &= np.array_equal(u, u2) and np.array_equal(p, p2) and np.array_equal(n, n2)
    good &= len(b1) == sm.n_batch
    b3 = next(sm.batches(4))
    good &= not np.array_equal(b1[0][0], b3[0])
    ok('5 sampler: distinct users, training positives, non-training negatives, keyed', good)


def test_scorer(T):
    for kind in ('E1', 'E2'):
        S = G.build_space(T, kind)
        sc = SG.Scorer(T, S, torch.device('cpu'))
        Q = S['n_queries']
        pop = torch.from_numpy(S['train_degree'].astype(np.float32))
        r = torch.Generator().manual_seed(9)
        model = GT.LightGCN(S['n_users'], S['n_items'], 3, 1)
        A = GT.norm_adj(S['n_users'], S['n_items'], S['train_u'], S['train_i'], 'cpu')
        with torch.no_grad():
            Fe = model.final(A)
        Ue, Ie = Fe[torch.from_numpy(S['q_user'])], Fe[S['n_users']:]

        def ties_fn(qs):
            x = (torch.randint(0, 5, (len(qs), S['n_items']), generator=r) - 2).float() * 0.5
            x[torch.rand(x.shape, generator=r) < 0.05] = -0.0
            return x
        fns = {'popularity': lambda qs: pop.unsqueeze(0).repeat(len(qs), 1), 'ties': ties_fn,
               'untrained': lambda qs: Ue[torch.from_numpy(np.asarray(qs))] @ Ie.T}
        for name, fn in fns.items():
            got, want = sc.run(fn, np.arange(Q), 7, brute=True)
            keys = [k for k in want if k in got and k != 'qs']
            same = all(np.array_equal(np.asarray(got[k]), np.asarray(want[k])) for k in keys)
            dec = SG.decomposition_check(got, want)
            pre = SG.o_prefix_violations(got['topO'], got['topC'], sc.region_np)
            ok('6 scorer %s %s: blocked = brute (%d fields)' % (kind, name, len(keys)), same)
            ok('6 scorer %s %s: decomposition exact, O-prefix' % (kind, name),
               dec['violations'] == 0 and dec['users'] == Q and pre == 0, json.dumps(dec))
        if kind == 'E2':
            s1 = got['s1_n'][:, 0] + got['s1_n'][:, 1]
            s3 = got['s3_n'].sum(1)
            mn = got['main_n'].sum(1)
            ok('6 E2 toy exercises S1 and S3 (some candidates dropped)',
               (s1 <= mn).all() and (s1 < mn).any() and (s3 <= mn).all() and (s3 < mn).any()
               and (got['main_n'][:, 1] > 0).all())
        tie = SG.constructed_ties(sc, torch.device('cpu'))
        ok('6 constructed ties at rank 20 (%s)' % kind, tie['passed'])


def run(args):
    p = subprocess.run([sys.executable, '-I'] + args, capture_output=True, text=True, cwd=tempfile.gettempdir())
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-3000:])
    return p.returncode


def test_trainer(d, out):
    tr = os.path.join(HERE, 'train_gowalla.py')
    base = ['--target', d, '--device', 'cpu', '--batch', '64', '--seed', '0']
    for kind, K, ep in (('gate', 2, 40),) + tuple(r + (30,) for r in RUNS):
        o = os.path.join(out, '%s_K%d' % (kind, K))
        rc = run([tr, '--kind', kind, '--K', str(K), '--epochs', str(ep), '--out', o] + base)
        meta = json.load(open(os.path.join(o, 'meta.json'))) if rc == 0 else {}
        field = 'gate_best_recall20' if kind == 'gate' else 'best_valid_recall20'
        ok('7 trainer %s K=%d runs and writes meta.json' % (kind, K), rc == 0 and field in meta
           and os.path.exists(os.path.join(o, 'best.pt')))
    rc = run([tr, '--kind', 'E2', '--K', '0', '--epochs', '5', '--out', os.path.join(out, 'timing'), '--time-epochs', '2'] + base)
    ok('7 trainer timing mode', rc == 0 and os.path.exists(os.path.join(out, 'timing', 'timing.json')))
    a, b = os.path.join(out, 'straight'), os.path.join(out, 'resumed')
    args = ['--kind', 'E2', '--K', '2', '--epochs', '60'] + base
    rc1 = run([tr, '--out', a] + args)
    rc2 = run([tr, '--out', b, '--stop-after', '25'] + args)
    rc3 = run([tr, '--out', b] + args)
    same = False
    if rc1 == rc2 == rc3 == 0:
        sa = torch.load(os.path.join(a, 'state.pt'), weights_only=False)
        sb = torch.load(os.path.join(b, 'state.pt'), weights_only=False)
        ba = torch.load(os.path.join(a, 'best.pt'), weights_only=False)
        bb = torch.load(os.path.join(b, 'best.pt'), weights_only=False)
        same = (torch.equal(sa['E'], sb['E']) and torch.equal(ba['E'], bb['E'])
                and sa['st']['hist'] == sb['st']['hist'] and sa['st']['epoch'] == sb['st']['epoch'])
    ok('7 interrupted after epoch 25 and resumed = uninterrupted', same)


def test_full(d, out, runs):
    sg = os.path.join(HERE, 'score_gowalla.py')
    T = G.load_target(d)
    for kind, model in (('E2', 'popularity'), ('E1', 'popularity')) + tuple((kind, 'K%d' % K) for kind, K in RUNS):
        name = '%s_%s' % (kind, model)
        o = os.path.join(out, name)
        source = ['popularity'] if model == 'popularity' else ['run', '--run', os.path.join(runs, name)]
        rc = run([sg, '--target', d, '--kind', kind, '--mode', 'full', '--out', o, '--device', 'cpu', '--block', '9', '--model'] + source)
        meta = json.load(open(os.path.join(o, 'meta.json'))) if rc == 0 else {}
        ok('8 scorer full %s %s: checks pass' % (kind, model), rc == 0 and meta.get('passed') is True)
        if rc or model != 'popularity':
            continue
        c = np.load(os.path.join(o, 'counts.npz'))
        S = G.build_space(T, kind)
        pop = S['train_degree'].astype(np.float32)
        good = True
        for q in range(S['n_queries']):
            known = np.zeros(S['n_items'], dtype=bool)
            known[S['known'][1][S['known'][0][q]:S['known'][0][q + 1]]] = True
            pos = S['test'][1][S['test'][0][q]:S['test'][0][q + 1]]
            m = c['q'] == q
            for reg in (0, 1):
                cand = ~known & (S['region'] == reg)
                if not cand.any():
                    continue
                direct = np.mean([[1.0 if pop[p] > pop[x] else (0.5 if pop[p] == pop[x] else 0.0)
                                   for x in np.flatnonzero(cand)] for p in pos])
                n_ = c['main_n'][m][:, reg]
                a_ = c['main_above'][m][:, reg]
                t_ = c['main_ties'][m][:, reg]
                fromc = np.sum(n_ - a_ - t_ + 0.5 * t_) / (len(pos) * n_[0])
                good &= abs(direct - fromc) < 1e-12
        ok('8 scorer full %s: AUC from counts = direct AUC' % kind, good)


def direct_over_O(T, kind, E, K, positive, hidden):
    """Mean Recall@20 and NDCG@20 over O from the target's pairs alone: a query's positives are its pairs
    of role positive; its pairs of the roles in hidden are not ranked. Rows of E: users, then locations."""
    ur, lr, key = T['user_rel'], T['loc_rel'], G.tie_key(T['n_locs'])
    pairs = list(zip(T['pair_user'].tolist(), T['pair_loc'].tolist(), T['pair_role'].tolist()))
    if kind == 'E1':
        nu, ni, user_row, loc_row = int((ur >= 0).sum()), int((lr >= 0).sum()), lambda u: int(ur[u]), lambda x: int(lr[x])
        train = [(user_row(u), loc_row(x)) for u, x, ro in pairs if ro == G.ROLE_TRAIN]
    else:
        nu, ni, user_row, loc_row = len(ur), len(lr), int, int
        train = [(u, x) for u, x, ro in pairs if ro in (G.ROLE_TRAIN, G.ROLE_EXTRA)]
    m = GT.LightGCN(nu, ni, K, 0)
    with torch.no_grad():
        m.E.copy_(E)
        F_ = m.final(GT.norm_adj(nu, ni, [a for a, _ in train], [b for _, b in train], 'cpu')).detach()
    out = []
    for u in np.flatnonzero(ur >= 0):
        role = {x: ro for v, x, ro in pairs if v == u}
        pos = {x for x, ro in role.items() if ro == positive}
        ranked = [x for x in range(len(lr)) if lr[x] >= 0 and role.get(x) not in hidden]
        s = {x: float(F_[user_row(u)] @ F_[nu + loc_row(x)]) for x in ranked}
        if pos:
            out.append(official_recall_ndcg(sorted(ranked, key=lambda x: (-s[x], key[x]))[:G.TOPK], pos))
    return np.mean(out, axis=0)


def test_selection(T, runs, scores):
    for kind, K in RUNS:
        name, train_roles = '%s_K%d' % (kind, K), {'E1': (G.ROLE_TRAIN,), 'E2': (G.ROLE_TRAIN, G.ROLE_EXTRA)}[kind]
        d = os.path.join(runs, name)
        best, last = (torch.load(os.path.join(d, f), weights_only=False) for f in ('best.pt', 'state.pt'))
        with open(os.path.join(d, 'meta.json')) as f:
            meta = json.load(f)
        hist = {h[0]: h[1:3] for h in meta['history']}
        want = [direct_over_O(T, kind, E, K, G.ROLE_VALID, train_roles) for E in (best['E'], last['E'])]
        ok('9 %s K=%d: validation Recall@20, NDCG@20 = direct computation' % (kind, K),
           best['epoch'] == meta['best_epoch'] and meta['best_valid_recall20'] == max(h[0] for h in hist.values())
           and np.allclose([hist[best['epoch']], hist[meta['epochs_run']]], want, atol=1e-12),
           'recall %.4f at epoch %d, %.4f at epoch %d' % (want[0][0], best['epoch'], want[1][0], meta['epochs_run']))
        z = np.load(os.path.join(scores, name, 'topk.npz'))
        want = direct_over_O(T, kind, best['E'], K, G.ROLE_TEST, (G.ROLE_TRAIN, G.ROLE_VALID, G.ROLE_EXTRA))
        ok('9 %s K=%d: the scorer\'s Recall@20, NDCG@20 over O = direct' % (kind, K),
           np.allclose([z['recall_O'].mean(), z['ndcg_O'].mean()], want, atol=1e-12), 'recall %.4f' % want[0])


def main():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, 'target')
        os.makedirs(d)
        T = make_toy_target(d)
        test_ordered()
        test_topk()
        test_metrics()
        test_model(T)
        test_sampler(T)
        test_scorer(T)
        test_trainer(d, os.path.join(tmp, 'runs'))
        test_full(d, os.path.join(tmp, 'scores'), os.path.join(tmp, 'runs'))
        test_selection(T, os.path.join(tmp, 'runs'), os.path.join(tmp, 'scores'))
    print('ALL PASSED' if not FAILS else 'FAILED: %s' % FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
