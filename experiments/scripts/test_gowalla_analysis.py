"""Toy tests of analyze_gowalla.py, summarize_gowalla.py and project_gowalla_timing.py.

Writes a small synthetic target (30 release users, 300 locations, with cells, shared coordinates
and degrees) and fake runs in the file layout of the trainer and scorer, with known scores. S1, S2,
S3 and every count are made here by loops and direct comparison, so the analysis's own candidate
numbers are tested against them, and every statistic is recomputed from the scores by a second,
naive code path:
  1. AUC over O, U and C, W, S1, S2 and S3 per user equal loops over (positive, candidate) pairs
  2. the records of models and pairs equal naive means; c = c_bar + Cov(W, c) / W; the margin is
     positive exactly when delta_target and delta_O have opposite signs
  3. bootstrap intervals equal explicit resampling of users, and of whole home cells
  4. users dropped by S1 and S2 leave every mean and their number is recorded
  5. Recall@20, NDCG@20, U intrusion and the share of dropped pairs equal direct counts
  6. the five categories of Section 7
  7. tier 1 and tier 2 use their own seeds; the same inputs give byte-identical records
  8. a missing run, a failed scorer check, another target, another checkpoint or epoch, another
     configuration, an unfinished training, an altered count file or a wrong candidate number
     stops the analysis and nothing is written
  9. the summary is written and holds every pair; the projection equals a hand calculation
 10. with --target: on the real target, where 32-bit integers would overflow, the analysis's
     candidate numbers equal the composition table written by build_gowalla_target.py
 11. with --target and --scored: the files score_gowalla.py really wrote for the untrained K = 3
     model (the HPC checks job, runs/checks) pass every check of the analysis; no value is printed
numpy only, no torch, no trained model: about 10 s and, with --target, 510 MB.

usage: python -I test_gowalla_analysis.py [--target ../results/gowalla_target [--scored CHECKS_DIR]]
"""
import argparse
import contextlib
import csv
import io
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_gowalla as A  # noqa: E402
import gowalla_common as G  # noqa: E402
import project_gowalla_timing as PT  # noqa: E402
import summarize_gowalla as SM  # noqa: E402

Q, L, REPS = 30, 300, 200
BINS = ((1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 10**9))      # design Section 5, S2
FAILS = []


def ok(name, cond, detail=''):
    print('%-74s %s %s' % (name, 'ok' if cond else 'FAIL', detail), flush=True)
    if not cond:
        FAILS.append(name)


def quiet(f, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args)


# ---------- toy target and fake runs

def make_target(d):
    """30 release users among 80 and 100 release locations among 300, all ids permuted. Built-in cases:
    release user 0 trains only on locations without a valid coordinate and user 1 only in a cell without
    U locations (S1 drops both); user 2 has every U location of degree 3 or more (no common bin: S2 drops
    it) and user 3 every one of degree 5 or more (one common bin)."""
    r = np.random.default_rng(3)
    rel_u, perm = np.sort(r.choice(80, Q, replace=False)), r.permutation(L)
    others, rel_l, U = np.setdiff1d(np.arange(80), rel_u), perm[:100], perm[100:]
    nowhere, only_O, plain = rel_l[:12], rel_l[12:26], rel_l[26:]
    cell = 1000 + 7 * r.integers(0, 6, L)
    cell[nowhere], cell[U[:5]], cell[only_O] = -1, -1, 5000
    role = {}
    for n, u in enumerate(rel_u):
        k = int(r.integers(1, 6))                                # 1 to 5 positives, one validation pair
        own = r.choice(rel_l if n > 1 else plain, 12, replace=False)
        if n < 2:
            own = np.r_[own[:k + 1], (nowhere, only_O)[n][:6]]
        for j, x in enumerate(own):
            role[(u, x)] = G.ROLE_TEST if j < k else (G.ROLE_VALID if j == k else G.ROLE_TRAIN)
        for x in r.choice(U, int(r.integers(0, 9)) if n > 3 else 0, replace=False):
            role[(u, x)] = G.ROLE_EXTRA

    def degree():                                                # E2 training pairs per location
        return np.bincount([x for (_, x), ro in role.items() if ro in (G.ROLE_TRAIN, G.ROLE_EXTRA)], minlength=L)

    isU = np.isin(np.arange(L), U)
    want = np.where(isU, r.choice([1, 1, 2, 3, 5], L), r.integers(4, 45, L))
    want[plain[:10]] = 4                                         # so that user 3 keeps one common bin
    for x, short in enumerate(np.maximum(want - degree(), 0)):
        for u in r.choice(others, short, replace=False):
            role[(u, x)] = G.ROLE_EXTRA
    for n, least in ((2, 3), (3, 5)):
        for x in np.flatnonzero(isU & (degree() >= least)):
            role[(rel_u[n], x)] = G.ROLE_EXTRA
    user_rel, loc_rel, qt = np.full(80, -1, dtype=np.int32), np.full(L, -1, dtype=np.int32), np.empty(Q, dtype=np.int64)
    user_rel[rel_u], loc_rel[rel_l] = r.permutation(Q), r.permutation(100)
    qt[user_rel[rel_u]] = rel_u
    keys, z = sorted(role), np.zeros(L)
    arrays = {'user_snap': np.arange(80, dtype=np.int64), 'loc_snap': np.arange(L, dtype=np.int64), 'loc_lat': z, 'loc_lon': z,
              'loc_ncoord': np.ones(L, dtype=np.int32), 'loc_valid': cell >= 0, 'loc_cell': cell.astype(np.int64),
              'loc_coordid': r.integers(0, 260, L).astype(np.int32),          # many locations share a coordinate
              'loc_rel': loc_rel, 'user_rel': user_rel, 'query_target': qt,
              'query_home_cell': r.integers(0, 7, Q).astype(np.int64) * 11,
              'pair_user': np.array([k[0] for k in keys], dtype=np.int32),
              'pair_loc': np.array([k[1] for k in keys], dtype=np.int32),
              'pair_role': np.array([role[k] for k in keys], dtype=np.int8)}
    os.makedirs(d)
    for k in G.TARGET_ARRAYS:
        G.save_array(d, k, arrays[k])
    G.write_json(os.path.join(d, 'summary.json'), {'toy': True})
    with open(os.path.join(d, 'target_files.sha256'), 'w', encoding='ascii', newline='\n') as f:
        for name in sorted([k + '.npy' for k in G.TARGET_ARRAYS] + ['summary.json']):
            f.write('%s  %s\n' % (G.sha256_file(os.path.join(d, name)), name))
    return G.load_target(d)


class World:
    """Every user's candidates, S1 and S3 sets and every location's degree bin, by loops over the toy
    pairs and locations, and the scores: what the fake scorer and the naive path share."""

    def __init__(self, T):
        self.T, self.isU = T, T['loc_rel'] < 0
        cell, coord = T['loc_cell'], T['loc_coordid']
        self.known, self.test, train = (np.zeros((Q, L), bool) for _ in range(3))
        self.deg = np.zeros(L, dtype=np.int64)
        for u, x, ro in zip(T['pair_user'], T['pair_loc'], T['pair_role']):
            q, in_train = T['user_rel'][u], ro in (G.ROLE_TRAIN, G.ROLE_EXTRA)
            self.deg[x] += in_train
            if q >= 0:
                self.known[q, x], self.test[q, x], train[q, x] = True, ro == G.ROLE_TEST, in_train
        self.bin = np.array([[lo <= n <= hi for lo, hi in BINS].index(True) for n in self.deg])
        self.cand = ~self.known
        self.local, self.dup = np.zeros((Q, L), bool), np.zeros((Q, L), bool)
        for q in range(Q):
            cells = {cell[x] for x in np.flatnonzero(train[q]) if cell[x] >= 0}
            coords = {coord[x] for x in np.flatnonzero(self.known[q])}
            self.local[q] = [cell[x] in cells for x in range(L)]
            self.dup[q] = [coord[x] in coords for x in range(L)]
        self.signal = np.random.default_rng(4).standard_normal((Q, L)) + 1.2 * self.test

    def scores(self, kind, model, seed):
        if model == 'popularity':
            s = np.tile(self.deg if kind == 'E2' else self.deg // 2, (Q, 1))
        else:
            K = A.LAYERS[model]
            r = np.random.default_rng([60, K, seed, int(kind == 'E2')])
            s = self.signal + (1.6 - 0.2 * K) * r.standard_normal((Q, L)) + (0.5 + 0.1 * K) * ~self.isU
            s = np.round(s, 1)                                   # exact ties
        return s.astype(np.float32)


def write_run(W, runs, kind, model, seed, sha):
    """counts.npz, topk.npz and the two meta.json files, as score_gowalla.py and train_gowalla.py write them."""
    S, key = W.scores(kind, model, seed), G.tie_key(L)
    sets = {'main': W.cand}
    if kind == 'E2':
        sets.update(s1=W.cand & W.local, s3=W.cand & ~W.dup)
    col = {'q': [], 'loc': [], 'score': []}
    for name in list(sets) + (['s2'] if kind == 'E2' else []):
        for x in ('_above', '_ties', '_n'):
            col[name + x] = []
    reg = (~W.isU, W.isU)
    for q in range(Q):
        for p in np.flatnonzero(W.test[q]):
            gt, eq = S[q] > S[q, p], S[q] == S[q, p]
            for x, v in (('q', q), ('loc', p), ('score', S[q, p])):
                col[x].append(v)
            for name, m in sets.items():
                for x, f in (('_above', gt), ('_ties', eq), ('_n', np.ones(L, bool))):
                    col[name + x].append([int((m[q] & g & f).sum()) if kind == 'E2' or i == 0 else 0 for i, g in enumerate(reg)])
            if kind == 'E2':
                for x, f in (('_above', gt), ('_ties', eq), ('_n', np.ones(L, bool))):
                    col['s2' + x].append([np.bincount(W.bin[W.cand[q] & g & f], minlength=8) for g in reg])
    d = os.path.join(runs, kind, '%s_s%d' % (model, seed), 'score')
    os.makedirs(d)
    out = {k: np.asarray(v) for k, v in col.items()}
    out = {k: v.astype(np.float32 if k == 'score' else np.int32) for k, v in out.items()}
    np.savez_compressed(os.path.join(d, 'counts.npz'), **out)
    tops = {}
    for r, space in (('O', ~W.isU), ('C', np.ones(L, bool) if kind == 'E2' else ~W.isU)):
        tops[r] = np.stack([sorted(np.flatnonzero((W.cand[q] | W.test[q]) & space), key=lambda x: (-S[q, x], key[x]))[:20]
                            for q in range(Q)]).astype(np.int32)
    ind, idx = G.csr(*np.nonzero(W.test), Q)
    rO, nO, _ = G.topk_metrics(tops['O'], ind, idx)
    rC, nC, _ = G.topk_metrics(tops['C'], ind, idx)
    np.savez_compressed(os.path.join(d, 'topk.npz'), q=np.arange(Q, dtype=np.int32), topO_loc=tops['O'], topC_loc=tops['C'],
                        recall_O=rO, ndcg_O=nO, recall_C=rC, ndcg_C=nC, u_in_topC=W.isU[tops['C']].sum(1).astype(np.int16))
    code = {'toy.py': '0'}
    src = {'model': 'popularity'}
    if model != 'popularity':
        best = 'sha-%s-%s-%d' % (kind, model, seed)
        src = {'model': 'run', 'K': A.LAYERS[model], 'seed': seed, 'epoch': 10, 'best_sha256': best}
        G.write_json(os.path.join(d, '..', 'meta.json'), {
            'kind': kind, 'K': A.LAYERS[model], 'seed': seed, 'stopped': 'early_stopping', 'epochs_run': 60, 'best_epoch': 10,
            'best_valid_recall20': 0.1, 'train_seconds': 5.0, 'device': 'toy', 'target_files_sha256': sha,
            'best_sha256': best, 'code_sha256': code, 'config': A.CONFIG})
    G.write_json(os.path.join(d, 'meta.json'), {
        'kind': kind, 'mode': 'full', 'source': src, 'passed': True, 'target_files_sha256': sha, 'seconds': 1.0,
        'device': 'toy', 'code_sha256': code,
        'files_sha256': {f: G.sha256_file(os.path.join(d, f)) for f in ('counts.npz', 'topk.npz')}})
    return S, tops


# ---------- the naive path

def pair_auc(S, q, pos, cand):
    """AUC of one user from every (positive, candidate) pair, without counts above or ties."""
    p, n = S[q, pos][:, None], S[q, cand][None, :]
    return float(np.mean((p > n) + 0.5 * (p == n))) if len(cand) else np.nan


def naive(W, S, est):
    """W, AUC over O, U and the target score per user, straight from the scores."""
    out = np.full((4, Q), np.nan)
    for q in range(Q):
        pos = np.flatnonzero(W.test[q])
        m = W.cand[q] & {'S1': W.local[q], 'S3': ~W.dup[q]}.get(est, np.ones(L, bool))
        O, U = np.flatnonzero(m & ~W.isU), np.flatnonzero(m & W.isU)
        if est == 'S2':
            w = len(U) / (len(O) + len(U))
            common = [b for b in range(8) if (W.bin[O] == b).any() and (W.bin[U] == b).any()]
            if not common:
                continue
            Oc = O[np.isin(W.bin[O], common)]
            share = [np.mean(W.bin[Oc] == b) for b in common]
            o = pair_auc(S, q, pos, Oc)
            u = sum(h * pair_auc(S, q, pos, U[W.bin[U] == b]) for h, b in zip(share, common))
            out[:, q] = w, o, u, (1 - w) * o + w * u
        elif len(O) and len(U):
            out[:, q] = (len(U) / (len(O) + len(U)), pair_auc(S, q, pos, O), pair_auc(S, q, pos, U),
                         pair_auc(S, q, pos, np.concatenate([O, U])))
    return out


def read_records(d):
    with open(os.path.join(d, 'records.tsv'), encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    R = {(x['estimand'], x['subject'], x['seed'], x['quantity'], x['cluster']):
         (float(x['value']), float(x['lo']), float(x['hi']), int(x['n_queries'])) for x in rows}
    return rows, R


def near(a, b):
    """Equal up to the 10 significant digits of records.tsv."""
    return bool(np.allclose(a, b, rtol=1e-9, atol=1e-9))


def pair_naive(a, b):
    """Every AUC quantity of a pair from two 4 x Q arrays of naive(), by the design's formulas."""
    keep = ~np.isnan(a[0])
    w, dO, dU = a[0][keep], (a[1] - b[1])[keep], (a[2] - b[2])[keep]
    D_O, D_U, Wm, cu = dO.mean(), dU.mean(), w.mean(), dO - dU
    cov = np.mean((w - w.mean()) * (cu - cu.mean()))
    c = D_O - D_U + cov / Wm
    return {'delta_O': D_O, 'delta_U': D_U, 'delta_target': (a[3] - b[3])[keep].mean(), 'delta_U_minus_O': D_U - D_O,
            'c_bar': D_O - D_U, 'c': c, 'c_star': abs(D_O) / Wm, 'margin': c * np.sign(D_O) - abs(D_O) / Wm, 'cov_W_c': cov}


def test_records(W, data, out, seeds):
    rows, R = read_records(out)
    ok('2 keys are unique', len(R) == len(rows), '%d records' % len(rows))
    base = {}
    for est in A.ESTIMANDS:
        for m in A.MODELS:
            ss = (0,) if m == 'popularity' else seeds
            for s in ss:
                base[(est, m, s)] = naive(W, data[('E2', m, s)][0], est)
            base[(est, m, 'mean')] = np.mean([base[(est, m, s)] for s in ss], axis=0)
        good = good_n = True
        for m in A.MODELS:
            for s in ((0,) if m == 'popularity' else seeds) + ('mean',):
                v = base[(est, m, s)]
                keep = ~np.isnan(v[0])
                got = [R[('E2_' + est, m, str(s), k, 'user')] for k in ('auc_O', 'auc_U', 'auc_C', 'auc_U_minus_O', 'auc_C_minus_O')]
                want = [v[1][keep].mean(), v[2][keep].mean(), v[3][keep].mean(), (v[2] - v[1])[keep].mean(), (v[3] - v[1])[keep].mean()]
                good &= near([g[0] for g in got], want)
                good_n &= all(g[3] == keep.sum() for g in got)
        ok('1 %s: model AUCs equal pair loops, every seed and the mean' % est, good)
        dropped = Q - int(keep.sum())
        ok('4 %s: users kept and dropped are recorded' % est, good_n and dropped == {'primary': 0, 'S1': 2, 'S2': 1, 'S3': 0}[est]
           and R[('E2_' + est, 'coverage', 'all', 'users_dropped', 'user')][0] == dropped
           and near(R[('E2_' + est, 'coverage', 'all', 'W', 'user')][0], base[(est, 'popularity', 0)][0][keep].mean()),
           '%d dropped' % dropped)
        good = signs = True
        for x, y in A.PAIRS:
            for s in seeds + ('mean',):
                v = pair_naive(*(base[(est, m, 0 if m == 'popularity' and s != 'mean' else s)] for m in (x, y)))
                got = {k: R[('E2_' + est, '%s-%s' % (x, y), str(s), k, 'user')][0] for k in v}
                good &= all(near(got[k], v[k]) for k in v)
                signs &= (got['margin'] > 0) == (got['delta_O'] * got['delta_target'] < 0)
        ok('2 %s: pairs equal the formulas, every seed and the mean' % est, good)
        ok('2 %s: margin > 0 exactly for opposite signs' % est, signs)
    kept = []
    for q in range(Q):
        in_U = set(W.bin[W.cand[q] & W.isU])
        share = np.mean([b in in_U for b in W.bin[W.cand[q] & ~W.isU]])
        if share > 0:
            kept.append(share)
    ok('4 S2: mean share of O candidates kept', near(R[('E2_S2', 'coverage', 'all', 'O_share_kept', 'user')][0], np.mean(kept)),
       '%.2f to %.2f' % (min(kept), max(kept)))

    # top-20 quantities
    good, top = True, {}
    for m in A.MODELS:
        s = 0
        tops = data[('E2', m, s)][1]
        hO = np.array([W.test[q][tops['O'][q]].sum() for q in range(Q)])
        hC = np.array([W.test[q][tops['C'][q]].sum() for q in range(Q)])
        nu = np.array([W.isU[tops['C'][q]].sum() for q in range(Q)])
        npos = W.test.sum(1)
        want = {'recall_O': (hO / npos).mean(), 'recall_C': (hC / npos).mean(), 'recall_C_minus_O': ((hC - hO) / npos).mean(),
                'u_in_top20': nu.mean(), 'any_u_in_top20': (nu > 0).mean(), 'top20_dropped': (hO.sum() - hC.sum()) / hO.sum()}
        good &= all(near(R[('E2_primary', m, str(s), k, 'user')][0], want[k]) for k in want)
        top[m] = want
    ok('5 Recall@20, U intrusion and dropped pairs equal direct counts', good)
    ok('5 the same for pairs', all(near(R[('E2_primary', '%s-%s' % (x, y), '0', 'delta_' + k, 'user')][0], top[x][k] - top[y][k])
                                  for x, y in A.PAIRS for k in top['mf']))

    # E1 and the training side
    good = True
    for m in A.MODELS:
        for s in (0,) if m == 'popularity' else seeds:
            e1 = np.array([pair_auc(data[('E1', m, s)][0], q, np.flatnonzero(W.test[q]), np.flatnonzero(W.cand[q] & ~W.isU)) for q in range(Q)])
            good &= near(R[('E1_benchmark', m, str(s), 'auc_O', 'user')][0], e1.mean())
            good &= near(R[('training_side', m, str(s), 'auc_O', 'user')][0], (base[('primary', m, s)][1] - e1).mean())
    ok('2 E1 AUC over O and the training-side difference', good)
    ok('2 the gate is recorded against the published values', near(R[('gate', 'lgcn3', '0', 'recall_minus_published', 'user')][0], 0.18 - 0.1823)
       and near(R[('gate', 'lgcn2', '0', 'ndcg_minus_published', 'user')][0], 0.15 - 0.1524)
       and R[('gate', 'lgcn3', '0', 'best_epoch', 'user')][0] == 840)

    # bootstrap: explicit resampling for the primary pair, seed mean
    x, y = (base[('primary', m, 'mean')] for m in A.PAIRS[0])
    for cluster, labels, key in (('user', np.arange(Q), 'gowalla|user'), ('home_cell', W.T['query_home_cell'], 'gowalla|home_cell')):
        boot = A.Boot(labels, REPS, key)
        groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        reps = []
        for w in boot.K:
            idx = np.concatenate([np.tile(g, int(k)) for g, k in zip(groups, w) if k])
            reps.append(pair_naive(x[:, idx], y[:, idx]))
        good = bool((boot.K.sum(1) == len(groups)).all())
        for k in ('delta_O', 'delta_U', 'delta_target', 'delta_U_minus_O', 'c', 'c_star', 'margin'):
            _, lo, hi, _ = R[('E2_primary', '-'.join(A.PAIRS[0]), 'mean', k, cluster)]
            good &= near((lo, hi), np.percentile([r[k] for r in reps], (2.5, 97.5)))
        ok('3 intervals equal explicit resampling (%s, %d clusters)' % (cluster, len(groups)), good)


def test_categories(out):
    c = A.category
    ok('6 categories of Section 7',
       c((1, .5, 2), (-1, -2, -.5)) == 'reversal' and c((-1, -2, -.5), (1, .5, 2)) == 'reversal'
       and c((1, .5, 2), (1, .5, 2)) == 'resolved_same_sign' and c((.1, -.5, 2), (1, .5, 2)) == 'newly_resolved'
       and c((1, .5, 2), (.1, -.5, 2)) == 'no_longer_resolved' and c((0, -1, 1), (0, -1, 1)) == 'unresolved_in_both')
    _, R = read_records(out)
    with open(os.path.join(out, 'categories.tsv'), encoding='utf-8', newline='') as f:
        cats = list(csv.DictReader(f, delimiter='\t'))
    names = {'auc': ('delta_O', 'delta_target'), 'recall': ('delta_recall_O', 'delta_recall_C'), 'ndcg': ('delta_ndcg_O', 'delta_ndcg_C')}
    good = all(x['category'] == c(*(R[(x['estimand'], x['pair'], x['seed'], k, x['cluster'])] for k in names[x['metric']])) for x in cats)
    ok('6 categories.tsv follows from records.tsv', good, '%d rows' % len(cats))


def test_refusals(target, runs, d):
    def refuses(name, spoil, want):
        r, o = os.path.join(d, 'bad'), os.path.join(d, 'bad_out')
        shutil.copytree(runs, r)
        spoil(r)
        try:
            quiet(A.main, [r, target, o, '--tier', '1', '--reps', '10'])
            msg = 'no refusal'
        except SystemExit as e:
            msg = str(e)
        ok('8 refuses: ' + name, want in msg and not os.path.exists(os.path.join(o, 'records.tsv')), '' if want in msg else msg)
        shutil.rmtree(r)

    def edit(path, **change):
        def f(r):
            p = os.path.join(r, *path.split('/'))
            G.write_json(p, dict(A.read_json(p), **change))
        return f

    def alter(col, rehash):
        def f(r):                                                # one more O candidate in col for the last user
            p, m = (os.path.join(r, 'E2', 'mf_s1', 'score', x) for x in ('counts.npz', 'meta.json'))
            with np.load(p) as z:
                c = {k: z[k] for k in z.files}
            c[col][c['q'] == c['q'][-1], 0] += 1
            np.savez_compressed(p, **c)
            if rehash:
                meta = A.read_json(m)
                meta['files_sha256']['counts.npz'] = G.sha256_file(p)
                G.write_json(m, meta)
        return f

    refuses('a missing run', lambda r: shutil.rmtree(os.path.join(r, 'E2', 'lgcn2_s4')), 'E2/lgcn2_s4')
    refuses('a failed scorer check', edit('E2/lgcn3_s0/score/meta.json', passed=False), 'checks')
    refuses('another target build', edit('E2/mf_s2/score/meta.json', target_files_sha256='x'), 'another build')
    refuses('another checkpoint', edit('E2/mf_s2/meta.json', best_sha256='x'), 'not the selected one')
    refuses('a checkpoint of another epoch', edit('E2/lgcn3_s2/meta.json', best_epoch=20), 'not from the selected epoch')
    refuses('an unfinished training', edit('E1/lgcn3_s3/meta.json', stopped=None), 'did not finish')
    refuses('another configuration', edit('E1/lgcn2_s2/meta.json', config=dict(A.CONFIG, max_epochs=50)), 'not the configuration')
    refuses('an altered count file', alter('main_above', False), 'differs from its recorded sha256')
    refuses('a wrong S1 candidate number', alter('s1_n', True), 's1: candidate numbers differ')


def test_projection(d):
    ok('9 longest-job-first schedule', PT.makespan([3, 3, 2, 2, 2], 2) == 7 and PT.makespan([5], 4) == 5 and PT.makespan([1] * 6, 3) == 2)
    for kind, f in (('E1', 1.0), ('E2', 10.0)):
        for K in PT.KS:
            p = os.path.join(d, 'train_%s_K%d' % (kind, K))
            os.makedirs(p)
            G.write_json(os.path.join(p, 'timing.json'), {'device': 'toy', 'epoch_seconds': [f * (K + 2), f * (K + 1)], 'setup_seconds': 30.0,
                                                          'eval_pass_seconds': 3.0, 'peak_gpu_gib': 1.0})
        for m in ('popularity', 'random'):
            p = os.path.join(d, 'score_%s_%s' % (kind, m))
            os.makedirs(p)
            G.write_json(os.path.join(p, 'timing.json'), {'device': 'toy', 'projected_seconds_all_queries': 60.0 * f, 'setup_seconds': 20.0,
                                                          'peak_gpu_gib': 2.0})
    h, fits = quiet(PT.main, [d, '--gpus', '1,4', '--save-seconds', '2'])
    want = (30 + 1000 * 50 + 100 * 3 + 50 * 2 + 20 + 600) / 3600             # E2, K = 3
    ok('9 hours of one E2 K = 3 job', abs(h[('E2', 3)] - want) < 1e-12, '%.3f h' % want)
    n1, n2 = len(PT.tier_jobs(h, 1)), len(PT.tier_jobs(h, 2))
    ok('9 jobs per tier match the analysis', n1 == len(A.needed_runs(1)) and n2 == len(A.needed_runs(2)), '%d and %d' % (n1, n2))
    total = sum(PT.tier_jobs(h, 1))
    ok('9 one GPU takes the sum of the jobs', abs(PT.makespan(PT.tier_jobs(h, 1), 1) - total) < 1e-9 and fits[(1, 1)] == (total <= 336))


def test_real_target(path):
    tg, s = A.Target(path), A.read_json(os.path.join(path, 'summary.json'))
    comp, main_, gone = s['composition'], tg.n['main'], tg.n['main'] - tg.n['s3']
    W, local = main_[:, 1] / main_.sum(1), tg.n['s1'].sum(1)
    S1, S3 = comp['S1'], comp['S3']['dropped_candidates_per_query']
    ok('10 W per user: mean, minimum, median, maximum',
       near([W.mean(), W.min(), np.median(W), W.max()], [s['queries']['W_q'][k] for k in ('mean', 'min', 'median', 'max')]))
    ok('10 locations per region and degree bin', tg.bins.tolist() == [comp['S2_bins'][g] for g in 'OU'])
    ok('10 S1: local candidates (mean, maximum) and mean U share',
       near([local.mean(), local.max(), (tg.n['s1'][:, 1] / local).mean()],
            [S1['local_candidates_per_query']['mean'], S1['local_candidates_per_query']['max'], S1['U_share_of_local_candidates']['mean']]))
    ok('10 S3: removed O and U candidates (mean, maximum)',
       near(np.r_[gone.mean(0), gone.max(0)], [S3[g][k] for k in ('mean', 'max') for g in 'OU']))


def test_real_scorer(checks, target):
    tg = A.Target(target)
    for kind, estimands in (('E1', ()), ('E2', A.ESTIMANDS)):
        u = A.load_score(os.path.join(checks, 'full_%s_random' % kind), kind, tg)      # stops at the first failed check
        values = [A.o_values(u)] + [A.user_values(u, est) for est in estimands]
        ok('11 %s: the files of the real scorer pass every check' % kind,
           all(np.isfinite(v['auc_O']).all() for v in values), '%d users' % tg.Q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', help='the real target folder, for parts 10 and 11')
    ap.add_argument('--scored', help='the fetched runs/checks folder, for part 11')
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        target, runs = os.path.join(d, 'target'), os.path.join(d, 'runs')
        T = make_target(target)
        W = World(T)
        data = {}
        for kind, m, s in A.needed_runs(1):
            data[(kind, m, s)] = write_run(W, runs, kind, m, s, T['files_sha256'])
        for K in (3, 2):
            os.makedirs(os.path.join(runs, 'gate', 'K%d' % K))
            G.write_json(os.path.join(runs, 'gate', 'K%d' % K, 'meta.json'),
                         {'kind': 'gate', 'K': K, 'seed': 0, 'config': A.GATE_CONFIG, 'target_files_sha256': T['files_sha256'],
                          'gate_best_recall20': 0.18, 'gate_ndcg20_at_best': 0.15, 'gate_best_epoch': 840})
        out1, out2, again = (os.path.join(d, x) for x in ('tier1', 'tier2', 'again'))
        arg = lambda o, tier: [runs, target, o, '--tier', str(tier), '--reps', str(REPS)]
        quiet(A.main, arg(out1, 1))
        test_records(W, data, out1, (0, 1, 2, 3, 4))
        test_categories(out1)
        quiet(A.main, arg(again, 1))
        same = all(open(os.path.join(out1, f), 'rb').read() == open(os.path.join(again, f), 'rb').read()
                   for f in ('records.tsv', 'categories.tsv', 'runs.tsv', 'analysis.json'))
        ok('7 the same inputs give byte-identical outputs', same)
        quiet(A.main, arg(out2, 2))
        _, R2 = read_records(out2)
        seeds2 = {k[2] for k in R2 if k[0] == 'E2_primary' and k[1] == 'lgcn3'}
        ok('7 tier 2 uses E2 seeds 0-2 and E1 seeds 0-4', seeds2 == {'0', '1', '2', 'mean'}
           and {k[2] for k in R2 if k[0] == 'E1_benchmark' and k[1] == 'lgcn3'} == {'0', '1', '2', '3', '4', 'mean'})
        print('--- tier 2 statistics')
        test_records(W, data, out2, (0, 1, 2))
        test_refusals(target, runs, d)
        quiet(SM.main, out1)
        with open(os.path.join(out1, 'summary.md'), encoding='utf-8') as f:
            md = f.read()
        ok('9 the summary holds every pair', all(md.count(SM.pair_name('-'.join(p))) >= 10 for p in A.PAIRS), '%d lines' % md.count('\n'))
        test_projection(os.path.join(d, 'timing'))
    if a.target:
        test_real_target(a.target)
    if a.target and a.scored:
        test_real_scorer(a.scored, a.target)
    print('ALL PASSED' if not FAILS else 'FAILED: %s' % FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
