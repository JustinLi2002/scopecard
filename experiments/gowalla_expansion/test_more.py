"""Tests of the SimpleX and BSPM-EM programs for the Gowalla experiment. Toy data only.

  1 simplex   the official model (official/simplex/src/SimpleX.py, unchanged) with small stand-ins for the RecBox
              classes it imports: loss and gradients of a batch, several optimiser steps, ranking vectors
  2 stopping  the epoch rule reproduces the 41 epochs of the official Gowalla log
  3 bspm      the official class (official/bspm/model.py, unchanged) with stand-ins for sparsesvd and torchdiffeq,
              and the dense formula in float64; items with the same users get the same score
  4 factors   the eigenvalue routine against a dense solver, also with repeated eigenvalues and with other
              components; item classes and components against direct computation
  5 chain     the toy target of test_gowalla_toy.py: training (gate, E1, E2), a run cut off and resumed (the same
              weights on the processor; on a GPU sums are not repeatable to the last bit, so the same loss to 0.1%),
              factors, the scorer's checks, AUCs and counts by degree against direct computation
  6 analysis  the toy runs of test_gowalla_analysis.py with fake runs of both new models: AUCs, differences and
              outcomes of all 15 pairs in the six estimands against pair loops; refusals

usage: python -I test_more.py [--device cpu] [--only NAME ...]     numpy and torch; scipy for the official BSPM class
"""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'scripts')]
import analyze_gowalla as A  # noqa: E402
import analyze_gowalla_local as AL  # noqa: E402
import analyze_more as AM  # noqa: E402
import fit_bspm as FB  # noqa: E402
import gowalla_common as G  # noqa: E402
import more_models as M  # noqa: E402
import score_more as SM  # noqa: E402
import test_gowalla_analysis as TA  # noqa: E402
import test_gowalla_local as TL  # noqa: E402
import test_gowalla_toy as TT  # noqa: E402
import train_simplex as TS  # noqa: E402

OFFICIAL = os.path.join(HERE, 'official')
FAILS, DEV = [], 'cpu'


def ok(name, cond, detail=''):
    print('%-92s %s %s' % (name, 'ok' if cond else 'FAIL', detail), flush=True)
    if not cond:
        FAILS.append(name)


def quiet(f, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args)


def exits(f, *args):
    """The message with which f stops, or None."""
    try:
        quiet(f, *args)
    except SystemExit as e:
        return str(e.code) if e.code else None
    return None


def official(path, stand_ins):
    """An official module, with stand_ins for the packages it imports."""
    kept = {k: sys.modules.get(k) for k in stand_ins}
    sys.modules.update(stand_ins)
    try:
        spec = importlib.util.spec_from_file_location('official_' + os.path.basename(path)[:-3], os.path.join(OFFICIAL, path))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        for k, x in kept.items():
            if x is None:
                del sys.modules[k]
            else:
                sys.modules[k] = x


def module(name, **contents):
    m = types.ModuleType(name)
    m.__dict__.update(contents)
    return m


def toy_pairs(r, n_users, n_items, longest):
    """Distinct pairs; user 0 has one item, user 1 the most; every item has a user."""
    size = np.r_[1, longest, r.integers(1, longest // 2, n_users - 2)]
    pairs = {(u, int(i)) for u in range(n_users) for i in r.choice(n_items, size[u], replace=False)}
    for i in set(range(n_items)) - {i for _, i in pairs}:
        pairs.add((int(r.integers(2, n_users)), i))
    u, i = np.array(sorted(pairs)).T
    return u.astype(np.int64), i.astype(np.int64)


# ---------- 1 SimpleX against the official model

def recbox():
    """Stand-ins for the RecBox 0.0.4 classes: the embedding tables, the loss and its regulariser."""
    nn = torch.nn

    class MatchingModel(nn.Module):
        def __init__(self, feature_map, model_id='', gpu=-1, embedding_regularizer=None, net_regularizer=None, num_negs=1,
                     embedding_initializer=None, **kwargs):
            super().__init__()
            self.num_negs, self.lam, self.device = num_negs, embedding_regularizer, torch.device('cpu')

        def compile(self, lr, margin=None, negative_weight=None, **kwargs):
            self.margin, self.weight = margin, negative_weight
            self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        def to_device(self, x):
            return x

        def get_total_loss(self, y_pred, labels):
            pos, neg = torch.relu(1 - y_pred[:, 0]), torch.relu(y_pred[:, 1:] - self.margin)
            loss = (pos + neg.mean(dim=-1) * self.weight).mean()
            for table in self.embedding_layer.children():
                loss = loss + (self.lam / 2) * torch.norm(table.weight, 2) ** 2
            return loss

    class EmbeddingDictLayer(nn.Module):
        def __init__(self, size, dim):
            super().__init__()
            self.user, self.item = nn.Embedding(size[0] + 1, dim), nn.Embedding(size[1] + 1, dim)
            self.hist = nn.Embedding(size[1] + 2, dim, padding_idx=0)

        def forward(self, x, feature_source):
            if feature_source == 'user':
                return {'user_id': self.user(x['user_id']), 'user_history': self.hist(x['user_history'])}
            return {'item_id': self.item(x['item_id'])}

        def dict2tensor(self, d):
            return d['item_id']
    return {'recbox': module('recbox'), 'recbox.matching': module('recbox.matching'), 'recbox.matching.pytorch': module('recbox.matching.pytorch'),
            'recbox.matching.pytorch.models': module('recbox.matching.pytorch.models', MatchingModel=MatchingModel),
            'recbox.matching.pytorch.layers': module('recbox.matching.pytorch.layers', EmbeddingDictLayer=EmbeddingDictLayer, EmbeddingLayer=None)}


class Scale(torch.nn.Module):
    """Dropout with a given mask."""
    mask = 1.0

    def forward(self, x):
        return x * self.mask


def simplex():
    r = np.random.default_rng(1)
    nu, ni = 40, 70
    u, i = toy_pairs(r, nu, ni, 24)
    indptr, indices = G.csr(u, i, nu)
    for margin, std in ((0.05, 0.3), (0.9, 1e-4)):                         # the second starts as the official configuration does
        cfg = dict(M.SIMPLEX, num_negs=30, batch_size=16, margin=margin, init_std=std, lr=0.01, embedding_regularizer=1e-3,
                   negative_weight=250.0 if std > 0.1 else 2.5)
        mine = M.SimpleX(nu, ni, indptr, indices, 3, DEV, cfg, torch.float64)
        net = official(os.path.join('simplex', 'src', 'SimpleX.py'), recbox()).SimpleX(
            (nu, ni), learning_rate=cfg['lr'], embedding_dim=64, num_negs=30, net_dropout=0.1, aggregator='user_attention', gamma=0.8,
            embedding_regularizer=cfg['embedding_regularizer'], similarity_score='cosine', margin=margin,
            negative_weight=cfg['negative_weight']).double()
        net.dropout = Scale()
        lay, agg = net.embedding_layer, net.behavior_aggregation
        named = {'user': (lay.user.weight, slice(0, nu)), 'item': (lay.item.weight, slice(0, ni)), 'hist': (lay.hist.weight, slice(1, ni + 1)),
                 'Wk': (agg.W_k[0].weight, slice(None)), 'bk': (agg.W_k[0].bias, slice(None)), 'Wv': (agg.W_v.weight, slice(None))}
        with torch.no_grad():
            for k, (p, rows) in named.items():
                p.zero_()                                                  # the spare rows stay zero
                p[rows] = mine.P[k].detach().cpu()

        def history(user, without=None):
            """The official input: the user's items, padded on the left; item k has the number k + 1."""
            h = [x + 1 for x in indices[indptr[user]:indptr[user + 1]] if x != without][-mine.max_len:]
            return [0] * (mine.max_len - len(h)) + h

        def close(what):
            return max(float((p.detach()[rows] - mine.P[k].detach().cpu()).abs().max()) if what == 'values' else
                       float((p.grad[rows] - mine.P[k].grad.cpu()).abs().max()) for k, (p, rows) in named.items())
        opt = torch.optim.Adam(list(mine.P.values()), lr=cfg['lr'])
        gen = torch.Generator().manual_seed(0)
        gaps, clipped, active = [], 0, 0
        for step in range(12):
            b = torch.from_numpy(r.choice(len(u), 16, replace=False))
            if step == 0:
                b[0] = 0                                                   # user 0: an empty history
            bu, bi = torch.from_numpy(u)[b], torch.from_numpy(i)[b]
            neg = torch.randint(0, ni, (16, 30), generator=gen)
            mask = (torch.rand((16, 64), generator=gen) < 0.9).double() / 0.9
            net.dropout.mask = mask
            net.optimizer.zero_grad()
            loss = net([{'user_id': bu, 'user_history': torch.tensor([history(int(a), int(c)) for a, c in zip(bu, bi)])},
                        {'item_id': torch.cat([bi.unsqueeze(1), neg], 1).reshape(-1)}, None])['loss']
            loss.backward()
            got = mine.loss_and_grads(*(x.to(DEV) for x in (bu, bi, neg, mask)))
            gaps.append([abs(float(loss) - float(got[0])), close('gradients')])
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            clipped += float(norm) > 10
            active += float(got[2]) > 0
            gaps[-1].append(abs(float(norm) - float(mine.clip())))
            net.optimizer.step()
            opt.step()
            gaps[-1].append(close('values'))
        g = np.max(gaps, 0)
        ok('1 margin %.2f: loss, gradients, norm and weights of 12 steps equal the official model' % margin, g.max() < 1e-9,
           'largest gaps %s; %d steps clipped, %d with active negatives' % (' '.join('%.0e' % x for x in g), clipped, active))
        ok('1 margin %.2f: %s' % (margin, 'every step has active negatives' if std > 0.1 else 'steps with and without active negatives and clipping'),
           active == 12 if std > 0.1 else 0 < active < 12 and 0 < clipped < 12)
        net.dropout.mask = 1.0
        with torch.no_grad():
            U = net.user_tower({'user_id': torch.arange(nu), 'user_history': torch.tensor([history(a) for a in range(nu)])})
            V = net.item_tower({'item_id': torch.arange(ni)})
        mu, mv = mine.ranking_vectors(torch.arange(nu, device=DEV), block=7)
        ok('1 margin %.2f: ranking vectors equal the official ones' % margin,
           max(float((U - mu.cpu()).abs().max()), float((V - mv.cpu()).abs().max())) < 1e-12, 'longest history cut from %d to %d' % (
               np.diff(indptr).max(), mine.max_len))
    full = M.SimpleX(29858, 40981, np.r_[0, np.full(29858, 2).cumsum()], np.zeros(59716, np.int64), 0)
    ok('1 parameters: the official 7,164,992 less the four spare rows', full.n_parameters() == 7164992 - 4 * 64)
    std = [float(full.P[k].detach().std()) for k in ('user', 'item', 'hist', 'Wk', 'Wv')]
    ok('1 initial weights: standard deviations 1e-4 and 0.125', all(abs(s / t - 1) < 0.03 for s, t in zip(std, (1e-4, 1e-4, 1e-4, 0.125, 0.125))))


# ---------- 2 the stopping rule on the official log

def stopping():
    path = os.path.join(OFFICIAL, 'simplex', 'results', 'SimpleX_gowalla_m1_013_4ecb0cbe.log')
    with open(path, encoding='utf-8') as f:
        lines = f.read().split('Start training')[-1].split('\n')
    ndcg = [float(re.search(r'NDCG\(k=20\): ([0-9.]+)', x).group(1)) for x in lines if '[Metrics]' in x][:41]
    stops, epoch, rates = [], 0, []
    for x in lines:
        epoch += '[Metrics]' in x
        if 'STOP' in x:
            stops.append(epoch)
        if 'Reduce learning rate' in x:
            rates.append(float(x.rsplit(' ', 1)[1]))
    st, mine, lr = TS.new_state(M.SIMPLEX), [], []
    for e, x in enumerate(ndcg, 1):
        if not TS.after_epoch(st, e, x, M.SIMPLEX):
            mine.append(e)
            lr.append(st['lr'])
        if st['stopped']:
            break
    ok('2 the rule stops, drops the rate and picks the best epoch as in the official log',
       mine == stops and np.allclose(lr, rates) and st['stopped'] == 'early_stopping' and (st['epoch'], st['best_epoch']) == (41, 38),
       'no improvement after epochs %s' % stops)


# ---------- 3 BSPM against the official class and the dense formula

def dense(u, i, nu, ni):
    R = np.zeros((nu, ni))
    R[u, i] = 1.0
    return R


def bspm_formula(R, k, beta=0.2, T=2.5):
    """The scores straight from the definition, in float64."""
    iu, ii = R.sum(1) ** -0.5, R.sum(0) ** -0.5
    N = iu[:, None] * R * ii
    V = np.linalg.svd(N)[2][:k].T
    P = N.T @ N
    y = beta * (R * ii) @ V @ V.T / ii + R @ P
    out, term = y.copy(), y
    for j in range(1, 5):
        term = -T / j * term @ P
        out = out + term
    return out


def odeint(func, y0, t, method):
    """torchdiffeq's fixed-step solvers: euler, and rk4 with the 3/8 rule."""
    ys = [y0]
    for a, b in zip(t[:-1], t[1:]):
        y, dt = ys[-1], b - a
        k1 = func(a, y)
        if method == 'euler':
            ys.append(y + dt * k1)
            continue
        if method != 'rk4':
            raise ValueError(method)
        k2 = func(a + dt / 3, y + dt * k1 / 3)
        k3 = func(a + dt * 2 / 3, y + dt * (k2 - k1 / 3))
        k4 = func(b, y + dt * (k1 - k2 + k3))
        ys.append(y + (k1 + 3 * (k2 + k3) + k4) * dt * 0.125)
    return torch.stack(ys)


def bspm():
    r = np.random.default_rng(2)
    nu, ni, k = 45, 60, 12
    u, i = toy_pairs(r, nu, ni - 6, 20)
    twins = [(a, ni - 6 + j) for j, c in enumerate((3, 3, 7, 7, 7, 11)) for a in u[i == c]]      # six items with the users of others
    u, i = np.r_[u, [a for a, _ in twins]], np.r_[i, [b for _, b in twins]]
    R = dense(u, i, nu, ni)
    want = bspm_formula(R, k)
    B = M.BSPM(u, i, nu, ni, DEV)
    cfg = dict(M.BSPM_EM, factor_dim=k)
    S = {'train_u': u, 'train_i': i, 'n_users': nu, 'n_items': ni, 'q_user': np.arange(nu), 'o_items': np.arange(ni)}
    _, U, rec = FB.fit(S, k, DEV, step=15)
    got = B.class_scores(np.arange(nu), U, cfg).T[:, B.label].cpu().numpy()
    gap = np.abs(got - want).max() / np.abs(want).max()
    ok('3 the scores equal the dense formula', gap < 1e-10, 'largest gap %.0e of the largest score; relative eigenvalue gap %.1e' % (gap, rec['relative_gap']))
    block = torch.cat([B.scores(np.arange(a, min(nu, a + 7)), U, cfg) for a in range(0, nu, 7)]).cpu().numpy()
    ok('3 float32 scores in blocks', np.abs(block - want).max() < 1e-6 * np.abs(want).max())
    ok('3 items with the same users have exactly the same score', B.n_classes == len(np.unique(R, axis=1).T) < ni - 5
       and all((block[:, a] == block[:, b]).all() for a, b in ((ni - 6, 3), (ni - 5, 3), (ni - 4, 7), (ni - 2, 7), (ni - 1, 11))), '%d classes' % B.n_classes)
    try:
        import scipy.sparse as sp
    except ImportError:
        print('3 no scipy here: the official BSPM class is not run', flush=True)
        return

    def sparsesvd(X, n):
        a, s, vt = np.linalg.svd(X.toarray(), full_matrices=False)
        return a[:, :n].T, s[:n], vt[:n]
    m = official(os.path.join('bspm', 'model.py'), {
        'world': module('world'), 'dataloader': module('dataloader', BasicDataset=object), 'sparsesvd': module('sparsesvd', sparsesvd=sparsesvd),
        'torchdiffeq': module('torchdiffeq', odeint=odeint)})
    conf = {'solver_idl': 'euler', 'solver_blr': 'euler', 'solver_shr': 'rk4', 'idl_beta': 0.2, 'factor_dim': k, 'T_idl': 1, 'K_idl': 1, 'T_b': 1,
            'K_b': 1, 'T_s': 2.5, 'K_s': 1, 'final_sharpening': True, 'sharpening_off': False, 't_point_combination': False}
    net = quiet(m.BSPM, sp.csr_matrix(R), conf)
    quiet(net.train)
    theirs = net.getUsersRating(np.arange(nu), 'gowalla')
    ok('3 the scores equal the official class', np.abs(got - theirs).max() < 1e-5 * np.abs(want).max(),
       'largest gap %.0e (the official code computes in float32)' % (np.abs(got - theirs).max() / np.abs(want).max()))


# ---------- 4 factors, classes, components

def factors():
    r = np.random.default_rng(3)
    nu, ni, k = 260, 300, 40
    u, i = toy_pairs(r, nu, ni, 30)
    iu = np.bincount(u, minlength=nu) ** -0.5
    N = iu[:, None] * dense(u, i, nu, ni) * np.bincount(i, minlength=ni) ** -0.5
    val, vec = np.linalg.eigh(N @ N.T)
    val, vec = val[::-1], vec[:, ::-1]
    B = M.BSPM(u, i, nu, ni, DEV)
    start = torch.from_numpy(r.standard_normal(nu)).to(DEV)
    got, X, res, m = M.lanczos(B.G, start, k, 1e-11, DEV, step=30)
    X = X.cpu().numpy()
    ok('4 the largest eigenpairs equal the dense solver', np.abs(got.cpu().numpy() - val[:k]).max() < 1e-12
       and np.abs(X @ X.T - vec[:, :k] @ vec[:, :k].T).max() < 1e-8, '%d of %d, basis of %d vectors, residual %.0e' % (k, nu, m, float(res.max())))
    # a diagonal operator with values that occur many times: one Krylov space holds one vector of each
    d = torch.from_numpy(np.sort(np.r_[np.full(6, 0.9), np.full(5, 0.7), r.uniform(0, 0.6, 50)])[::-1].copy()).to(DEV)
    got, X, res, _ = M.lanczos(lambda Y: d.unsqueeze(1) * Y, torch.from_numpy(r.standard_normal(61)).to(DEV), 11, 1e-10, DEV, step=10)
    rest = M.lanczos(lambda Y: d.unsqueeze(1) * Y, torch.from_numpy(r.standard_normal(61)).to(DEV), 1, 1e-6, DEV, step=10, deflate=X)[0]
    found = got.cpu().numpy()
    missed = float(rest[0]) > found[-1] + 1e-8
    ok('4 a repeated eigenvalue is found or the second start reports it', np.allclose(found, d[:11].cpu().numpy()) != missed,
       'found %d of 11, reported %s' % (int(np.isclose(found, d[:11].cpu().numpy()).sum()), missed))
    # a second, separate component: the factors stay on the one with the queries
    u2, i2 = toy_pairs(r, 30, 25, 8)
    uu, ii = np.r_[u, u2 + nu], np.r_[i, i2 + ni]
    S = {'train_u': uu, 'train_i': ii, 'n_users': nu + 30, 'n_items': ni + 25, 'q_user': np.arange(0, nu, 3), 'o_items': np.arange(0, ni, 2)}
    lu, li = M.components(uu, ii, nu + 30, ni + 25)
    _, U, rec = FB.fit(S, k, DEV, step=30)
    U = U.cpu().numpy()
    ok('4 with other components the factors are those of the component with the queries', np.abs(U[nu:]).max() == 0
       and np.abs(U[:nu] @ U[:nu].T - vec[:, :k] @ vec[:, :k].T).max() < 1e-8, '%d components, %d users outside' % (rec['components'], rec['users_outside']))
    S['q_user'] = np.r_[S['q_user'], nu + 1]
    ok('4 queries in two components stop the program', '2 components' in (exits(FB.fit, S, k, DEV) or ''))
    lab = np.r_[lu, li]                                                    # components against a search over the graph
    A_ = np.zeros((len(lab), len(lab)), bool)
    A_[uu, len(lu) + ii] = A_[len(lu) + ii, uu] = True
    seen, comp = np.full(len(lab), -1), 0
    for s in range(len(lab)):
        if seen[s] < 0:
            front = np.array([s])
            while len(front):
                seen[front] = comp
                front = np.flatnonzero(A_[front].any(0) & (seen < 0))
            comp += 1
    ok('4 components equal a graph search', len(np.unique(lab)) == comp and all(len(np.unique(lab[seen == c])) == 1 for c in range(comp)), '%d' % comp)
    few_u, few_i = np.array(sorted({(int(a), int(b)) for a, b in zip(r.integers(0, 6, 150), r.integers(0, 90, 150))})).T
    label, rep = M.item_classes(few_u, few_i, 6, 90)
    R = dense(few_u, few_i, 6, 90)
    same = (R[:, :, None] == R[:, None, :]).all(0)
    ok('4 item classes: the same label exactly for the same users', np.array_equal(same, label[:, None] == label[None, :])
       and np.array_equal(label[rep], np.arange(len(rep))), '%d classes of 90 items' % len(rep))


# ---------- 5 training, scoring and counting on the toy target

def pairs_auc(s, pos, cand):
    """AUC over the pairs, and the share of pairs closer than float32 can tell apart."""
    d = s[pos][:, None] - s[cand][None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean()), float((np.abs(d) < 1e-6).mean())


def chain(tmp):
    d = os.path.join(tmp, 'toy')
    os.makedirs(d)
    T = TT.make_toy_target(d)
    runs = os.path.join(tmp, 'runs')
    toy = json.dumps({'num_negs': 40, 'batch_size': 32, 'max_epochs': 14, 'lr': 0.003, 'init_std': 0.01, 'margin': 0.2, 'negative_weight': 5.0})
    for kind in ('gate', 'E1', 'E2'):
        run, S = os.path.join(runs, kind, 'simplex_s1'), G.build_space(T, kind)
        base = ['--target', d, '--kind', kind, '--seed', '1', '--device', DEV, '--set', toy, '--out']
        quiet(TS.main, base + [run])
        meta = A.read_json(os.path.join(run, 'meta.json'))
        best = torch.load(os.path.join(run, 'best.pt'), map_location='cpu', weights_only=False)
        quiet(TS.main, base + [run + '_cut', '--stop-after', '7'])
        saved = torch.load(os.path.join(run + '_cut', 'state.pt'), map_location='cpu', weights_only=False)['st']['epoch']
        quiet(TS.main, base + [run + '_cut'])
        again = torch.load(os.path.join(run + '_cut', 'best.pt'), map_location='cpu', weights_only=False)
        h, h2 = meta['history'], A.read_json(os.path.join(run + '_cut', 'meta.json'))['history']
        gap = max(abs(x[3] / y[3] - 1) for x, y in zip(h[5:8], h2[5:8]))    # epochs 6 to 8, the first after the saved one
        if DEV == 'cpu':
            same = all(torch.equal(best['P'][k], again['P'][k]) for k in best['P']) and h2 == h
        else:
            same = len(h2) >= 8 and gap < 1e-3
        ok('5 %s: a run cut off after epoch 7 and resumed from epoch 5 ends %s' % (kind, 'with the same weights' if DEV == 'cpu' else 'alike'),
           same and saved == 5, '%d epochs, best %d, %s; loss of epochs 6 to 8 within %.0e' % (meta['epochs_run'], meta['best_epoch'], meta['stopped'], gap))
        # the model selection, straight from the weights and the pairs
        net = M.SimpleX(S['n_users'], S['n_items'], *G.csr(S['train_u'], S['train_i'], S['n_users']), 0, 'cpu', best['config'], torch.float64)
        net.load(best['P'])
        U, V = net.ranking_vectors(torch.from_numpy(S['q_user']))
        X, key = (U @ V.T).numpy().astype(np.float32), G.tie_key(T['n_locs'])[S['item_loc']]
        pos, rec, ndcg = S['test' if kind == 'gate' else 'valid'], [], []
        for q in range(S['n_queries']):
            want = set(pos[1][pos[0][q]:pos[0][q + 1]].tolist())
            if want:
                seen = set(S['train_known'][1][S['train_known'][0][q]:S['train_known'][0][q + 1]].tolist())
                top = sorted((x for x in S['o_items'].tolist() if x not in seen), key=lambda x: (-X[q, x], key[x]))[:20]
                rec.append(len(want & set(top)) / len(want))
                ndcg.append(sum(1 / np.log2(j + 2) for j, x in enumerate(top) if x in want) / sum(1 / np.log2(j + 2) for j in range(min(20, len(want)))))
        k = 'gate_%s' if kind == 'gate' else 'best_valid_%s'
        ok('5 %s: Recall@20 and NDCG@20 at the best epoch equal a direct computation' % kind,
           abs(np.mean(rec) - meta[k % 'recall20']) < 1e-12 and abs(np.mean(ndcg) - meta[k % 'ndcg20']) < 1e-12, '%.4f %.4f' % (np.mean(rec), np.mean(ndcg)))
        ok('5 %s: loss falls and the history has every epoch' % kind, meta['history'][-1][3] < meta['history'][0][3] and [h[0] for h in meta['history']]
           == list(range(1, meta['epochs_run'] + 1)), '%.3f to %.3f' % (meta['history'][0][3], meta['history'][-1][3]))
        out = os.path.join(runs, kind, 'bspm_s0')
        quiet(FB.main, ['--target', d, '--kind', kind, '--out', out, '--device', DEV, '--factors', '9'])
        if kind == 'gate':
            R = dense(S['train_u'], S['train_i'], S['n_users'], S['n_items'])
            s, hit = bspm_formula(R, 9), []
            for q in range(S['n_queries']):
                order = np.argsort(-np.where(R[q] > 0, -np.inf, s[q]), kind='stable')[:20]
                p = S['test'][1][S['test'][0][q]:S['test'][0][q + 1]]
                hit.append(np.isin(p, order).mean())
            ok('5 gate: Recall@20 of BSPM equals the dense formula', abs(np.mean(hit) - A.read_json(os.path.join(out, 'meta.json'))['gate_recall20']) < 1e-12, '%.4f' % np.mean(hit))
    quiet(TS.main, ['--target', d, '--kind', 'E2', '--seed', '0', '--device', DEV, '--set', toy, '--out', os.path.join(tmp, 'time'), '--time-batches', '3'])
    t = A.read_json(os.path.join(tmp, 'time', 'timing.json'))
    ok('5 the timing run writes seconds and no metric', t['epoch_seconds'] > 0 and not any(x in json.dumps(t) for x in ('recall', 'best')))

    for kind in ('E1', 'E2'):
        S = G.build_space(T, kind)
        R = dense(S['train_u'], S['train_i'], S['n_users'], S['n_items'])
        for model, name in (('simplex', 'simplex_s1'), ('bspm', 'bspm_s0')):
            run = os.path.join(runs, kind, name)
            arg = ['--target', d, '--kind', kind, '--model', model, '--run', run, '--device', DEV, '--block', '8', '--out', os.path.join(run, 'score'), '--mode']
            ok('5 %s %s: the scorer equals direct comparison' % (kind, model), exits(SM.main, arg + ['brute', '--users', '30']) is None
               and A.read_json(os.path.join(run, 'score', 'checks.json'))['passed'])
            ok('5 %s %s: the full scoring passes its checks' % (kind, model), exits(SM.main, arg + ['full']) is None and os.path.exists(os.path.join(run, 'score', 'meta.json')))
            if model == 'bspm':
                X = bspm_formula(R, 9)[S['q_user']]
            else:
                ck = torch.load(os.path.join(run, 'best.pt'), map_location='cpu', weights_only=False)
                net = M.SimpleX(S['n_users'], S['n_items'], *G.csr(S['train_u'], S['train_i'], S['n_users']), 0, 'cpu', ck['config'], torch.float64)
                net.load(ck['P'])
                a, b = net.ranking_vectors(torch.from_numpy(S['q_user']))
                X = (a @ b.T).numpy()
            X = np.round(X / np.abs(X).max(), 7)                           # equal scores stay equal after rounding
            with np.load(os.path.join(run, 'score', 'counts.npz')) as z:
                c = {k: z[k] for k in z.files}
            first = np.r_[True, c['q'][1:] != c['q'][:-1]]
            npos = np.bincount(c['q'])
            gap, close = 0.0, 0                                            # SimpleX has no exact ties, so a pair may fall either way
            for r_ in ((0, 1) if kind == 'E2' else (0,)):
                n = c['main_n'][first][:, r_]
                mine = 1 - (np.bincount(c['q'], c['main_above'][:, r_] + 0.5 * c['main_ties'][:, r_])) / (npos * n)
                for q in range(S['n_queries']):
                    cand = np.setdiff1d(np.flatnonzero(S['region'] == r_), S['known'][1][S['known'][0][q]:S['known'][0][q + 1]])
                    want, share = pairs_auc(X[q], S['test'][1][S['test'][0][q]:S['test'][0][q + 1]], cand)
                    share *= model == 'simplex'
                    gap, close = max(gap, abs(mine[q] - want) - share), close + round(share * npos[q] * len(cand))
            ok('5 %s %s: AUC per user over O%s equals pair loops' % (kind, model, ' and U' if kind == 'E2' else ''), gap < 1e-9, '%.0e' % gap)
            if kind == 'E2':
                _, above, ties = TL.brute(T, X, SM.NC)
                with np.load(os.path.join(run, 'score', 'class_counts.npz')) as z:
                    differ = int(np.abs(z['above'] - above).sum() + np.abs(z['ties'] - ties).sum())
                    ok('5 E2 %s: counts by region and degree equal loops over the target' % model, differ <= 2 * close,
                       '%d above, %d ties, %d differ, %d pairs too close to tell' % (above.sum(), ties.sum(), differ, close))
    m = os.path.join(runs, 'E2', 'bspm_s0', 'meta.json')
    G.write_json(m, dict(A.read_json(m), factors_sha256='x'))
    ok('5 factors that are not those of the run stop the scorer', 'factors.npy' in (exits(SM.main, [
        '--target', d, '--kind', 'E2', '--model', 'bspm', '--run', os.path.dirname(m), '--device', DEV, '--out', os.path.join(tmp, 'no'), '--mode', 'brute']) or ''))


# ---------- 6 the analysis with fake runs

class Fake(TA.World):
    """The world of test_gowalla_analysis with the scores of one run of a new model."""

    def __init__(self, W, kind, model, seed):
        self.__dict__.update(W.__dict__)
        r = np.random.default_rng([61, AM.NEW.index(model), seed, int(kind == 'E2')])
        s = W.signal + (0.9 if model == 'simplex' else 1.3) * r.standard_normal((TA.Q, TA.L)) + (0.9 if model == 'simplex' else -0.4) * ~W.isU
        self.S = np.round(s, 1).astype(np.float32)

    def scores(self, *_):
        return self.S


def by_class(W, S):
    """n, above and ties per user, region and exact degree, by loops."""
    n, above, ties = (np.zeros((TA.Q, 2, 100), dtype=np.int64) for _ in range(3))
    for q in range(TA.Q):
        for x in np.flatnonzero(W.cand[q] & W.local[q]):
            at = (q, int(W.isU[x]), min(W.deg[x], 100) - 1)
            n[at] += 1
            above[at] += (S[q, x] > S[q, W.test[q]]).sum()
            ties[at] += (S[q, x] == S[q, W.test[q]]).sum()
    return n, above, ties


def analysis(tmp):
    target, old, new, counts, main_, post, out = (os.path.join(tmp, x) for x in ('target', 'old', 'new', 'counts', 'main', 'posthoc', 'out'))
    T = TA.make_target(target)
    W, sha, scores = TA.World(T), T['files_sha256'], {}

    def class_file(d, S, **extra):
        os.makedirs(d, exist_ok=True)
        n, above, ties = by_class(W, S)
        np.savez_compressed(os.path.join(d, 'class_counts.npz'), above=above.astype(np.int32), ties=ties.astype(np.int32))
        return dict({'classes': 100, 'users': TA.Q, 'passed': True, 'target_files_sha256': sha,
                     'n_sha256': AL.hashlib.sha256(n.astype(np.int32).tobytes()).hexdigest()}, **extra), G.sha256_file(os.path.join(d, 'class_counts.npz'))
    for kind, m, s in A.needed_runs(1):
        S, _ = TA.write_run(W, old, kind, m, s, sha)
        if kind == 'E2':
            scores[(m, s)] = S
            src = {'model': 'popularity'} if m == 'popularity' else {'model': 'run', 'K': A.LAYERS[m], 'seed': s, 'best_sha256': 'sha-E2-%s-%d' % (m, s)}
            d = os.path.join(counts, '%s_s%d' % (m, s))
            meta, h = class_file(d, S, source=src, partial=False, against_main_S1={'comparisons_that_differ': 0})
            G.write_json(os.path.join(d, 'meta.json'), dict(meta, files_sha256={'class_counts.npz': h}))
    for kind in ('E1', 'E2'):
        for m in AM.NEW:
            for s in AM.seeds_of(m):
                X = Fake(W, kind, m, s)
                TA.write_run(X, os.path.join(tmp, 'x'), kind, 'popularity', s, sha)     # the files of the scorer
                d = os.path.join(new, kind, '%s_s%d' % (m, s))
                shutil.copytree(os.path.join(tmp, 'x', kind, 'popularity_s%d' % s), d)
                shutil.rmtree(os.path.join(tmp, 'x'))
                key = 'sha-%s-%s-%d' % (kind, m, s)
                src = {'model': m, 'seed': s, 'epoch': 5, 'best_sha256': key} if m == 'simplex' else {'model': m, 'factors_sha256': key}
                sm = dict(A.read_json(os.path.join(d, 'score', 'meta.json')), source=src)
                if kind == 'E2':
                    scores[(m, s)] = X.S
                    extra, h = class_file(os.path.join(d, 'score'), X.S)
                    sm = dict(sm, **extra)
                    sm['files_sha256']['class_counts.npz'] = h
                G.write_json(os.path.join(d, 'score', 'meta.json'), sm)
                run = {'model': m, 'kind': kind, 'config': AM.CONFIG[m], 'target_files_sha256': sha, 'device': 'toy'}
                run.update({'seed': s, 'stopped': 'early_stopping', 'epochs_run': 8, 'best_epoch': 5, 'best_valid_ndcg20': 0.1, 'train_seconds': 1.0,
                            'best_sha256': key} if m == 'simplex' else {'factors_sha256': key, 'fit_seconds': 1.0})
                G.write_json(os.path.join(d, 'meta.json'), run)
    for m in AM.NEW:
        d = os.path.join(new, 'gate', m + '_s0')
        os.makedirs(d)
        G.write_json(os.path.join(d, 'meta.json'), {'model': m, 'kind': 'gate', 'config': AM.CONFIG[m], 'target_files_sha256': sha,
                                                    'gate_recall20': AM.PUBLISHED[m][0] + 0.001, 'gate_ndcg20': AM.PUBLISHED[m][1]})
    quiet(A.main, [old, target, main_, '--tier', '1', '--reps', '2000'])
    quiet(AL.main, [counts, target, main_, post])
    arg = {'new': new, 'old': old, 'counts': counts, 'target': target, 'main': main_, 'posthoc': post, 'out': out}

    def args(**change):
        return [x for k, v in dict(arg, **change).items() for x in ('--' + k, v)] + ['--joint', '1000']
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        AM.main(args())
    ok('6 the earlier models: every record and outcome equals the earlier analyses', 'numbers equal the earlier records' in text.getvalue(),
       text.getvalue().split('models: ')[-1].split('\n')[0])
    earlier = ['--earlier'] + [x for k in ('old', 'counts', 'target', 'main', 'posthoc') for x in ('--' + k, arg[k])]
    alone = io.StringIO()
    with contextlib.redirect_stdout(alone):
        AM.main(earlier)
    ok('6 --earlier compares the same numbers without the new runs', text.getvalue().split('the four earlier')[1].split('\n')[0]
       == alone.getvalue().split('the four earlier')[1].split('\n')[0] and 'E2_S1exact done' in alone.getvalue())
    other = os.path.join(tmp, 'other')
    shutil.copytree(main_, other)
    with open(os.path.join(other, 'records.tsv'), encoding='utf-8') as f:
        lines = f.read().split('\n')
    j = next(k for k, x in enumerate(lines) if x.startswith('gowalla\tE2_S2\tlgcn3-mf\tmean\tdelta_target\t'))
    w = lines[j].split('\t')
    w[5] = '%.10g' % (float(w[5]) + 2e-9)
    lines[j] = '\t'.join(w)
    with open(os.path.join(other, 'records.tsv'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))
    earlier[earlier.index('--main') + 1] = other
    ok('6 an earlier record that differs by 2e-9 stops the program', 'the earlier records differ' in (exits(AM.main, earlier) or ''))
    _, R = TA.read_records(out)
    with open(os.path.join(out, 'categories.tsv'), encoding='utf-8', newline='') as f:
        C = {(r['estimand'], r['metric'], r['pair'], r['seed'], r['cluster']): r['category'] for r in csv.DictReader(f, delimiter='\t')}
    eight = np.array([[lo <= g <= hi for lo, hi in TA.BINS].index(True) for g in W.deg])

    def per_user(est, S):
        """4 x users: W, AUC on O, on U, on the target; nan for a dropped user."""
        if est in A.ESTIMANDS:
            return TA.naive(W, S, est)
        x = [TL.naive(W, S[q], q, eight if est == 'S1S2' else W.deg) for q in range(TA.Q)]
        x = np.array([(np.nan,) * 3 if y is None else y for y in x]).T
        return np.vstack([x, (1 - x[0]) * x[1] + x[0] * x[2]])
    boot = A.Boot(np.arange(TA.Q), 2000, 'gowalla|user')
    for est in AM.ESTIMANDS:
        val = {k: per_user(est, S) for k, S in scores.items()}
        for m in AM.MODELS:
            val[(m, 'mean')] = np.mean([val[(m, s)] for s in AM.seeds_of(m)], axis=0)
        kept = ~np.isnan(val[('bspm', 0)][0])
        worst, right, count = 0.0, True, 0
        for x, y in AM.PAIRS:
            for s in AM.seeds_of(x, y) + ('mean',):
                a, b = (val[(m, 0 if m in AM.SINGLE and s != 'mean' else s)][:, kept] for m in (x, y))
                p, w, ends = '%s-%s' % (x, y), boot.K[:, kept].astype(float), {}
                for k, z in (('delta_O', a[1] - b[1]), ('delta_U', a[2] - b[2]), ('delta_target', a[3] - b[3])):
                    r = R[('E2_' + est, p, str(s), k, 'user')]
                    reps = w @ z / w.sum(1)
                    ends[k] = (z.mean(), np.percentile(reps, 2.5), np.percentile(reps, 97.5))
                    worst = max(worst, np.abs(np.subtract(r[:3], ends[k])).max())
                    count += 1
                right &= C[('E2_' + est, 'auc', p, str(s), 'user')] == A.category(ends['delta_O'], ends['delta_target'])
        ok('6 E2_%s: differences, intervals and outcomes of the 15 pairs equal pair loops' % est, worst < 1e-9 and right and count == 3 * (14 * 6 + 2),
           '%.0e, %d users' % (worst, kept.sum()))
    with open(os.path.join(out, 'joint.tsv'), encoding='utf-8', newline='') as f:
        J = list(csv.DictReader(f, delimiter='\t'))
    ok('6 45 simultaneous intervals around the estimates', len(J) == 45 and all(abs(float(r['estimate']) - R[('E2_primary', r['pair'], 'mean', r['quantity'], 'user')][0]) < 1e-9
                                                                              for r in J if r['quantity'] != 'delta_target_minus_delta_O'))
    with open(os.path.join(out, 'summary.md'), encoding='utf-8') as f:
        md = f.read()
    ok('6 the summary has every pair in every section', all(md.count('| %s-%s |' % p) == 10 for p in AM.PAIRS), '%d lines' % md.count('\n'))

    def refuses(name, want, change):
        bad, no = os.path.join(tmp, 'bad'), os.path.join(tmp, 'no')
        shutil.rmtree(bad, ignore_errors=True)
        shutil.copytree(new, bad)
        change(bad)
        msg = exits(AM.main, args(new=bad, out=no) + ['--reps', '20']) or 'no refusal'
        ok('6 refuses ' + name, want in msg and not os.path.exists(no), '' if want in msg else msg)

    def edit(path, **kw):
        def f(bad):
            p = os.path.join(bad, *path.split('/'))
            G.write_json(p, dict(A.read_json(p), **kw))
        return f

    def one_more(bad):
        d = os.path.join(bad, 'E2', 'simplex_s2', 'score')
        with np.load(os.path.join(d, 'class_counts.npz')) as z:
            c = {k: z[k] for k in z.files}
        c['above'][tuple(np.argwhere(c['above'] > 0)[0])] -= 1
        np.savez_compressed(os.path.join(d, 'class_counts.npz'), **c)
        m = A.read_json(os.path.join(d, 'meta.json'))
        m['files_sha256']['class_counts.npz'] = G.sha256_file(os.path.join(d, 'class_counts.npz'))
        G.write_json(os.path.join(d, 'meta.json'), m)
    refuses('a missing seed', 'missing runs', lambda b: shutil.rmtree(os.path.join(b, 'E2', 'simplex_s4')))
    refuses('another configuration', 'configuration', edit('E1/simplex_s0/meta.json', config=dict(M.SIMPLEX, margin=0.5)))
    refuses('an unfinished training', 'did not finish', edit('E2/simplex_s1/meta.json', stopped=None))
    refuses('another checkpoint', 'not the selected one', edit('E2/simplex_s1/meta.json', best_sha256='x'))
    refuses('other factors', 'factors', edit('E2/bspm_s0/meta.json', factors_sha256='x'))
    refuses('another target', 'target', edit('E1/bspm_s0/meta.json', target_files_sha256='x'))
    refuses('counts by degree that do not add up', 'add up', one_more)
    refuses('a gate outside 0.003', 'gate', edit('gate/bspm_s0/meta.json', gate_recall20=0.1885))


PARTS = {'simplex': simplex, 'stopping': stopping, 'bspm': bspm, 'factors': factors, 'chain': chain, 'analysis': analysis}


def main():
    global DEV
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--only', nargs='*', default=list(PARTS), choices=list(PARTS))
    a = ap.parse_args()
    DEV = a.device
    torch.set_num_threads(a.threads)
    for name in a.only:
        t = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            PARTS[name](*([tmp] if name in ('chain', 'analysis') else []))
        print('--- %s: %.1f s' % (name, time.perf_counter() - t), flush=True)
    print('TESTS_OK' if not FAILS else 'FAILED: ' + '; '.join(FAILS))
    sys.exit(bool(FAILS))


if __name__ == '__main__':
    main()
