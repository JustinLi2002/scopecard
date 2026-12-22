"""Toy tests of the post hoc scripts count_gowalla_local.py and analyze_gowalla_local.py.

Counting (needs torch; the 80-user toy of test_gowalla_toy.py, with checkpoints of random embeddings):
  1. n, above and ties per user, region and degree class equal loops over every (positive, candidate),
     with scores from a dense computation; popularity, K = 0 with many exact ties, K = 2 and 3; also with
     a pooled top class
  2. the S1 counts of the main scorer (score_gowalla.py) are reproduced; an altered count or another
     checkpoint stops the script and nothing is written
Analysis (numpy; the toy target and fake runs of test_gowalla_analysis.py, the main analysis run first):
  3. both matched estimands equal weighted comparisons over every candidate: each O candidate of a common
     bin has weight 1 / (their number), each U candidate n_O(bin) / (their number) / n_U(bin)
  4. records, dropped users, categories and intervals; popularity has equal AUCs at equal degree
  5. a missing, partial or altered count file, or other candidate numbers, stop the analysis

usage: python -I test_gowalla_local.py     (CPU, under a minute)
"""
import contextlib
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_gowalla as A  # noqa: E402
import analyze_gowalla_local as AL  # noqa: E402
import count_gowalla_local as C  # noqa: E402
import gowalla_common as G  # noqa: E402
import test_gowalla_analysis as TA  # noqa: E402

FAILS = []


def ok(name, cond, detail=''):
    print('%-86s %s %s' % (name, 'ok' if cond else 'FAIL', detail), flush=True)
    if not cond:
        FAILS.append(name)


def stops(f, argv, out):
    """f(argv) exits with a message and leaves no output behind."""
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            f(argv)
        except SystemExit as e:
            return bool(e.code) and not os.path.exists(out)
    return False


# ---------- counting

def brute(T, score, NC):
    """n, above, ties (users x region x class) by loops over the pairs of the target."""
    Q, L = T['n_queries'], T['n_locs']
    deg, mine, test, cells = np.zeros(L, int), [set() for _ in range(Q)], [set() for _ in range(Q)], [set() for _ in range(Q)]
    for u, x, r in zip(T['pair_user'].tolist(), T['pair_loc'].tolist(), T['pair_role'].tolist()):
        q, train = T['user_rel'][u], r in (G.ROLE_TRAIN, G.ROLE_EXTRA)
        deg[x] += train
        if q >= 0:
            mine[q].add(x)
            if r == G.ROLE_TEST:
                test[q].add(x)
            if train and T['loc_cell'][x] >= 0:
                cells[q].add(T['loc_cell'][x])
    n, above, ties = (np.zeros((Q, 2, NC), dtype=np.int64) for _ in range(3))
    for q in range(Q):
        for x in range(L):
            if x in mine[q] or T['loc_cell'][x] not in cells[q]:
                continue
            at = (q, int(T['loc_rel'][x] < 0), min(deg[x], NC) - 1)
            n[at] += 1
            for p in test[q]:
                above[at] += score[q, x] > score[q, p]
                ties[at] += score[q, x] == score[q, p]
    return n, above, ties


def dense_scores(T, S, E, K):
    """Scores of every query and location from the definition of LightGCN, in float64."""
    n = S['n_users'] + S['n_items']
    M = np.zeros((n, n))
    M[S['train_u'], S['n_users'] + S['train_i']] = 1.0
    M += M.T
    d = M.sum(1)
    M *= np.where(d > 0, d, 1)[:, None] ** -0.5 * np.where(d > 0, d, 1)[None, :] ** -0.5
    X = F = E.astype(np.float64)
    for _ in range(K):
        X = M @ X
        F = F + X
    F = F / (K + 1)
    return (F[S['q_user']] @ F[S['n_users']:].T).astype(np.float32)


def counting(tmp):
    import torch

    import test_gowalla_toy as TT
    d = os.path.join(tmp, 'target')
    os.makedirs(d)
    T = TT.make_toy_target(d)
    S = G.build_space(T, 'E2')
    r = np.random.default_rng(5)
    for model, K in (('popularity', None), ('mf', 0), ('lgcn2', 2), ('lgcn3', 3)):
        run = os.path.join(tmp, 'E2', model + '_s0')
        os.makedirs(run)
        if K is None:
            score, source = np.tile(S['train_degree'].astype(np.float32), (S['n_queries'], 1)), ['popularity']
        else:
            E = r.standard_normal((S['n_users'] + S['n_items'], 64)).astype(np.float32)
            if K == 0:                                        # small integers: exact dot products, many exact ties
                E = r.integers(-2, 3, E.shape).astype(np.float32)
                E[S['n_users'] + r.choice(500, 300, replace=False)] = E[S['n_users'] + r.integers(0, 20, 300)]
            torch.save({'E': torch.from_numpy(E), 'K': K, 'kind': 'E2', 'seed': 0, 'epoch': 10}, os.path.join(run, 'best.pt'))
            score, source = dense_scores(T, S, E, K), ['run', '--run', run]
        subprocess.run([sys.executable, '-I', '-W', 'ignore', os.path.join(HERE, 'score_gowalla.py'), '--target', d, '--kind', 'E2',
                        '--mode', 'full', '--model'] + source + ['--out', os.path.join(run, 'score'), '--device', 'cpu', '--block', '16'],
                       check=True, capture_output=True)
        for NC in (100, 4):
            C.NC = NC
            out = os.path.join(tmp, 'counts%d' % NC, model + '_s0')
            TA.quiet(C.main, ['--target', d, '--run', run, '--out', out, '--threads', '3'])
            n, above, ties = brute(T, score, NC)
            with np.load(os.path.join(out, 'class_counts.npz')) as z:
                same = np.array_equal(z['above'], above) and np.array_equal(z['ties'], ties)
            meta = json.load(open(os.path.join(out, 'meta.json'), encoding='utf-8'))
            ok('1 %s, %d classes: n, above and ties equal the loops' % (model, NC),
               same and meta['n_sha256'] == C.hashlib.sha256(n.astype(np.int32).tobytes()).hexdigest(),
               '%d candidates, %d above, %d ties' % (n.sum(), above.sum(), ties.sum()))
            ok('1 %s, %d classes: candidates from the target arrays (analysis)' % (model, NC), np.array_equal(AL.class_numbers(T), n))
            ok('2 %s, %d classes: the main scorer agrees in every comparison' % (model, NC), meta['against_main_S1']['comparisons_that_differ'] == 0)
        C.NC = 100
    # an altered count of the main scorer, with its recorded hash updated
    for model, name in (('popularity', 'popularity_s0'), ('lgcn3', 'lgcn3_s0')):
        bad, out = os.path.join(tmp, 'bad_' + model), os.path.join(tmp, 'out_' + model)
        shutil.copytree(os.path.join(tmp, 'E2', name), bad)
        with np.load(os.path.join(bad, 'score', 'counts.npz')) as z:
            c = {k: z[k] for k in z.files}
        c['s1_above'][3, 1] += 1
        np.savez_compressed(os.path.join(bad, 'score', 'counts.npz'), **c)
        m = json.load(open(os.path.join(bad, 'score', 'meta.json'), encoding='utf-8'))
        m['files_sha256']['counts.npz'] = G.sha256_file(os.path.join(bad, 'score', 'counts.npz'))
        G.write_json(os.path.join(bad, 'score', 'meta.json'), m)
        ok('2 %s: one altered S1 count stops the script' % model, stops(C.main, ['--target', d, '--run', bad, '--out', out], out))
    bad, out = os.path.join(tmp, 'bad_ck'), os.path.join(tmp, 'out_ck')
    shutil.copytree(os.path.join(tmp, 'E2', 'lgcn3_s0'), bad)
    shutil.copy(os.path.join(tmp, 'E2', 'lgcn2_s0', 'best.pt'), bad)
    ok('2 another checkpoint stops the script', stops(C.main, ['--target', d, '--run', bad, '--out', out], out))


# ---------- analysis

def weighted_auc(s, pos, cand, weight):
    """AUC of one user as a weighted share of (positive, candidate) comparisons."""
    return float(np.mean([sum(w * ((s[p] > s[x]) + 0.5 * (s[p] == s[x])) for x, w in zip(cand, weight)) for p in pos]))


def naive(W, s, q, bins):
    """(W_u, AUC on O, AUC on U) of one user at matched degree, candidate by candidate; None if dropped."""
    near = np.flatnonzero(W.cand[q] & W.local[q])
    O, U = [x for x in near if not W.isU[x]], [x for x in near if W.isU[x]]
    common = {bins[x] for x in O} & {bins[x] for x in U}
    if not common:
        return None
    Oc, Uc = [x for x in O if bins[x] in common], [x for x in U if bins[x] in common]
    nO, nU = ({b: sum(bins[x] == b for x in xs) for b in common} for xs in (Oc, Uc))
    pos = np.flatnonzero(W.test[q])
    return (len(U) / len(near), weighted_auc(s, pos, Oc, [1 / len(Oc)] * len(Oc)),
            weighted_auc(s, pos, Uc, [nO[bins[x]] / len(Oc) / nU[bins[x]] for x in Uc]))


def analysis(tmp):
    target, runs, counts = (os.path.join(tmp, x) for x in ('target', 'runs', 'counts'))
    T = TA.make_target(target)
    W = TA.World(T)
    scores = {}
    for kind, m, s in A.needed_runs(1):
        S, _ = TA.write_run(W, runs, kind, m, s, T['files_sha256'])
        if kind == 'E2':
            scores[(m, s)] = S
    main_out = os.path.join(tmp, 'main')
    TA.quiet(A.main, [runs, target, main_out, '--tier', '1', '--reps', '2000'])
    n = np.zeros((TA.Q, 2, 100), dtype=np.int64)
    cls = np.minimum(W.deg, 100) - 1
    for q in range(TA.Q):
        for x in np.flatnonzero(W.cand[q] & W.local[q]):
            n[q, int(W.isU[x]), cls[x]] += 1
    for (m, s), S in scores.items():
        d = os.path.join(counts, '%s_s%d' % (m, s))
        os.makedirs(d)
        above, ties = np.zeros_like(n), np.zeros_like(n)
        for q in range(TA.Q):
            for x in np.flatnonzero(W.cand[q] & W.local[q]):
                for p in np.flatnonzero(W.test[q]):
                    above[q, int(W.isU[x]), cls[x]] += S[q, x] > S[q, p]
                    ties[q, int(W.isU[x]), cls[x]] += S[q, x] == S[q, p]
        np.savez_compressed(os.path.join(d, 'class_counts.npz'), above=above.astype(np.int32), ties=ties.astype(np.int32))
        src = {'model': 'popularity'} if m == 'popularity' else {'model': 'run', 'K': A.LAYERS[m], 'seed': s, 'best_sha256': 'sha-E2-%s-%d' % (m, s)}
        G.write_json(os.path.join(d, 'meta.json'), {
            'source': src, 'classes': 100, 'users': TA.Q, 'partial': False, 'passed': True, 'target_files_sha256': T['files_sha256'],
            'n_sha256': C.hashlib.sha256(n.astype(np.int32).tobytes()).hexdigest(), 'against_main_S1': {'comparisons_that_differ': 0},
            'files_sha256': {'class_counts.npz': G.sha256_file(os.path.join(d, 'class_counts.npz'))}})
    out = os.path.join(tmp, 'posthoc')
    TA.quiet(AL.main, [counts, target, main_out, out])
    with open(os.path.join(out, 'records.tsv'), encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    rec = {(r['estimand'], r['subject'], r['seed'], r['quantity'], r['cluster']): (float(r['value']), float(r['lo']), float(r['hi']), int(r['n_queries'])) for r in rows}
    with open(os.path.join(out, 'categories.tsv'), encoding='utf-8', newline='') as f:
        cat = {(r['estimand'], r['pair'], r['seed'], r['cluster']): r['category'] for r in csv.DictReader(f, delimiter='\t')}

    eight = np.array([[lo <= g <= hi for lo, hi in TA.BINS].index(True) for g in W.deg])
    for est, bins in (('E2_S1S2', eight), ('E2_S1exact', W.deg)):
        per = {k: [naive(W, S[q], q, bins) for q in range(TA.Q)] for k, S in scores.items()}
        kept = [q for q in range(TA.Q) if per[('popularity', 0)][q] is not None]
        ok('4 %s: dropped users are counted' % est, rec[(est, 'coverage', 'all', 'users_dropped', 'user')][0] == TA.Q - len(kept) > 0,
           '%d of %d dropped' % (TA.Q - len(kept), TA.Q))
        worst = 0.0
        for (m, s), x in per.items():
            for i, k in ((1, 'auc_O'), (2, 'auc_U')):
                worst = max(worst, abs(np.mean([x[q][i] for q in kept]) - rec[(est, m, str(s), k, 'user')][0]))
        ok('3 %s: AUC on O and U of the 16 runs equal the weighted comparisons' % est, worst < 1e-9, '%.1e' % worst)
        worst, boot = 0.0, A.Boot(np.arange(TA.Q), 2000, 'gowalla|user')
        for x, y in A.PAIRS:
            for s in (0, 1, 2, 3, 4, 'mean'):
                def get(m):
                    seeds = (0,) if m == 'popularity' else (range(5) if s == 'mean' else (s,))
                    return np.mean([[per[(m, t)][q][1:] for q in kept] for t in seeds], axis=0)
                d = get(x) - get(y)
                w = np.array([per[('popularity', 0)][q][0] for q in kept])
                t = (1 - w) * d[:, 0] + w * d[:, 1]
                p = '%s-%s' % (x, y)
                for k, z in (('delta_O', d[:, 0]), ('delta_U', d[:, 1]), ('delta_target', t)):
                    r = rec[(est, p, str(s), k, 'user')]
                    g = boot.K[:, kept].astype(float)
                    reps = g @ z / g.sum(1)
                    worst = max(worst, abs(z.mean() - r[0]), abs(np.percentile(reps, 2.5) - r[1]), abs(np.percentile(reps, 97.5) - r[2]))
                o, c = (rec[(est, p, str(s), k, 'user')] for k in ('delta_O', 'delta_target'))
                so, sc = (int(v[1] > 0) - int(v[2] < 0) for v in (o, c))
                want = ('reversal' if so * sc < 0 else 'resolved_same_sign' if so * sc > 0 else 'no_longer_resolved' if so
                        else 'newly_resolved' if sc else 'unresolved_in_both')
                if cat[(est, p, str(s), 'user')] != want:
                    worst = np.inf
        ok('4 %s: differences, intervals and categories of all pairs and seeds' % est, worst < 1e-9, '%.1e' % worst)
    pop = [naive(W, scores[('popularity', 0)][q], q, W.deg) for q in range(TA.Q)]
    ok('4 popularity: equal AUCs on O and U at equal degree', max(abs(x[1] - x[2]) for x in pop if x) < 1e-12)
    ok('4 the summary has both estimands and all pairs', open(os.path.join(out, 'summary.md'), encoding='utf-8').read().count('/5 |') == 12)

    again = os.path.join(tmp, 'again')
    TA.quiet(AL.main, [counts, target, main_out, again])
    ok('4 the same input gives identical records', G.sha256_file(os.path.join(again, 'records.tsv')) == G.sha256_file(os.path.join(out, 'records.tsv')))

    def broken(change):
        bad, no = os.path.join(tmp, 'bad'), os.path.join(tmp, 'no')
        shutil.rmtree(bad, ignore_errors=True)
        shutil.copytree(counts, bad)
        change(os.path.join(bad, 'lgcn2_s3'))
        return stops(AL.main, [bad, target, main_out, no], no)

    def edit(**kw):
        def f(d):
            m = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
            m.update(kw)
            G.write_json(os.path.join(d, 'meta.json'), m)
        return f

    def alter(d, rehash=True):
        with np.load(os.path.join(d, 'class_counts.npz')) as z:
            x = {k: z[k] for k in z.files}
        at = np.argwhere(x['above'] > 0)[0]
        x['above'][tuple(at)] -= 1
        np.savez_compressed(os.path.join(d, 'class_counts.npz'), **x)
        if rehash:
            edit(files_sha256={'class_counts.npz': G.sha256_file(os.path.join(d, 'class_counts.npz'))})(d)

    for name, change in (('a missing run', shutil.rmtree), ('a partial run', edit(partial=True)), ('other candidate numbers', edit(n_sha256='0')),
                         ('another target', edit(target_files_sha256='0')), ('a file that differs from its hash', lambda d: alter(d, False)),
                         ('one altered count: S1 no longer equals the main analysis', alter)):
        ok('5 %s stops the analysis' % name, broken(change))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as t1:
        analysis(t1)
    if '--analysis-only' not in sys.argv:  # run the statistical tests without PyTorch
        with tempfile.TemporaryDirectory() as t2:
            counting(t2)
    print('ALL PASSED' if not FAILS else 'FAILED: ' + '; '.join(FAILS))
    sys.exit(bool(FAILS))
