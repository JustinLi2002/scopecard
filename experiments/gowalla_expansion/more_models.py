"""SimpleX and BSPM-EM for the Gowalla experiment. PyTorch and numpy only.

Design: experiments/GOWALLA_EXPANSION_DESIGN.md. Index spaces, training sets, the tie key and the scorer are
those of experiments/scripts (gowalla_common.py, gowalla_torch.py, score_gowalla.py), imported unchanged.

SimpleX (Mao et al., CIKM 2021), re-implemented from the official code (reczoo/RecZoo at 88fae23f, Apache-2.0,
matching/cf/SimpleX, with RecBox 0.0.4). The official input files hold one padded history per training pair,
which cannot be built for the target (3.7 million pairs, histories of up to 1,908 items); here the histories come
from the training matrix in CSR form. The computation is the same (test_more.py compares it with the official
module). For a training pair (u, i) with u's other training items as history H:
  x_k   = e_u . tanh(W_k h_k + b),  k in H                    e, h: separate tables for users and history items
  a_k   = exp(x_k) / (sum_H exp(x) + (L - |H|) + 1e-9)        L: longest history of the training set. The official
                                                              softmax runs over the padded sequence, where every
                                                              padded position has x = 0 and adds exp(0) = 1
  v_u   = normalize(gamma e_u + (1 - gamma) W_v sum_H a_k h_k),  then dropout on v_u in training
  s_ui  = v_u . normalize(e_i)
  loss  = mean over the batch of relu(1 - s_ui) + w mean_j relu(s_uj - m),  j: items drawn uniformly with
          replacement, training items not excluded
          + lambda / 2 times the squared norm of the three embedding tables
Gradients are clipped to norm 10, then Adam. For ranking, H is u's whole training list, cut to its last L items.
The spare rows of the official tables (out-of-vocabulary, padding) take part in nothing and are left out.

BSPM-EM (Choi et al., SIGIR 2023), from the official code (jeongwhanchoi/BSPM at c5cdcfa1, MIT). It has no
training. With the training matrix R (users x items), degrees D_U and D_I, N = D_U^-1/2 R D_I^-1/2, P = N^T N and
V the first 448 right singular vectors of N, the scores of user u with row r are
  y0    = beta r D_I^-1/2 V V^T D_I^1/2 + r P
  score = y0 (I - T P + T^2 P^2 / 2 - T^3 P^3 / 6 + T^4 P^4 / 24)    one RK4 step of size T for y' = -y P
On the target, P would be 1.3 million x 1.3 million. Everything is therefore computed on the user side, which
is the same algebra: with G = N N^T, K = N D_I^1/2 N^T and U the first 448 left singular vectors,
  r D_I^-1/2 V V^T D_I^1/2 = z N D_I^1/2 with z = sqrt(d_u) U_u U^T,     r P = sqrt(d_u) (e_u K) N,
  score = beta z N D_I^1/2 + [beta z K (c1 + c2 G + c3 G^2 + c4 G^3) + sqrt(d_u) e_u K (c0 + ... + c4 G^4)] N
where c_j = (-T)^j / j!. Items visited by exactly the same users have the same score by definition. They are
scored once and share the value, so rounding cannot order them.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

SIMPLEX = {'lr': 1e-4, 'batch_size': 256, 'num_negs': 2000, 'embed_size': 64, 'gamma': 0.8, 'margin': 0.9,
           'negative_weight': 250.0, 'embedding_regularizer': 1e-7, 'net_dropout': 0.1, 'max_epochs': 100,
           'patience': 3, 'min_delta': 1e-6, 'lr_factor': 0.1, 'min_lr': 1e-6, 'max_gradient_norm': 10.0,
           'init_std': 1e-4, 'monitor': 'NDCG@20, every epoch'}
BSPM_EM = {'factor_dim': 448, 'idl_beta': 0.2, 'T_b': 1.0, 'K_b': 1, 'solver_blr': 'euler', 'T_s': 2.5, 'K_s': 1,
           'solver_shr': 'rk4', 'final_sharpening': True}
EMBEDDINGS = ('user', 'item', 'hist')


# ---------- SimpleX

class SimpleX:
    """Parameters self.P (a dict of leaf tensors) and the training histories (CSR over users) on one device."""

    def __init__(self, n_users, n_items, indptr, indices, seed, device='cpu', cfg=SIMPLEX, dtype=torch.float32):
        self.cfg, self.dev, self.dtype = dict(cfg), torch.device(device), dtype
        self.n_users, self.n_items, d = int(n_users), int(n_items), cfg['embed_size']
        self.indptr = torch.from_numpy(np.asarray(indptr, dtype=np.int64)).to(self.dev)
        self.indices = torch.from_numpy(np.asarray(indices, dtype=np.int64)).to(self.dev)
        self.max_len = int(np.diff(indptr).max()) - 1                      # the longest history of a training pair
        g = torch.Generator().manual_seed(int(seed))

        def normal(shape, std):
            return torch.empty(shape, dtype=torch.float32).normal_(0.0, std, generator=g).to(self.dev, dtype)
        xavier = math.sqrt(2.0 / (d + d))
        self.P = {'user': normal((self.n_users, d), cfg['init_std']), 'item': normal((self.n_items, d), cfg['init_std']),
                  'hist': normal((self.n_items, d), cfg['init_std']), 'Wk': normal((d, d), xavier),
                  'bk': torch.zeros(d, device=self.dev, dtype=dtype), 'Wv': normal((d, d), xavier)}
        for p in self.P.values():
            p.requires_grad_(True)
            p.grad = torch.zeros_like(p)

    def n_parameters(self):
        return sum(p.numel() for p in self.P.values())

    def histories(self, users, drop=None):
        """Flat histories of users: the row of every entry, its item, whether it counts, and |H| per row.
        With drop (one item per user), that training item is left out; without, the last L items are taken."""
        start, n = self.indptr[users], self.indptr[users + 1] - self.indptr[users]
        if drop is None:
            over = (n - self.max_len).clamp_min(0)
            start, n = start + over, n - over
        rows = torch.repeat_interleave(torch.arange(len(users), device=self.dev), n)
        first = torch.cumsum(n, 0) - n
        items = self.indices[torch.arange(len(rows), device=self.dev) + (start - first)[rows]]
        return (rows, items, None, n) if drop is None else (rows, items, items != drop[rows], n - 1)

    def user_vectors(self, eu, h, rows, keep, n):
        """v_u from the gathered rows eu (users) and h (history items)."""
        P, gamma = self.P, self.cfg['gamma']
        e = torch.exp((torch.tanh(h @ P['Wk'].T + P['bk']) * eu[rows]).sum(1))
        if keep is not None:
            e = e * keep
        total = torch.zeros(len(eu), device=self.dev, dtype=self.dtype).index_add(0, rows, e)
        total = total + (self.max_len - n) + 1e-9
        pooled = torch.zeros_like(eu).index_add(0, rows, (e / total[rows]).unsqueeze(1) * h)
        return F.normalize(gamma * eu + (1 - gamma) * (pooled @ P['Wv'].T))

    def loss_and_grads(self, users, pos, neg, mask=None):
        """The loss of one batch; its gradient goes to the .grad of every parameter. pos has one item per
        user, neg num_negs items per user. Only negatives above the margin have a gradient, so they are found
        first, without autograd, and only they enter the graph; loss and gradient are those of all of them."""
        P, c = self.P, self.cfg
        B, N = neg.shape
        rows, items, keep, n = self.histories(users, pos)
        eu, h, ep = (P[k].detach()[i].requires_grad_(True) for k, i in (('user', users), ('hist', items), ('item', pos)))
        v = self.user_vectors(eu, h, rows, keep, n)
        if mask is not None:
            v = v * mask
        with torch.no_grad():
            en = P['item'].detach().index_select(0, neg.reshape(-1))
            s = torch.bmm(en.view(B, N, -1), v.unsqueeze(2)).squeeze(2) / en.norm(dim=1).clamp_min(1e-12).view(B, N)
            r, j = torch.nonzero(s > c['margin'], as_tuple=True)
            del en, s
        active = neg[r, j]
        en = P['item'].detach()[active].requires_grad_(True)
        close = F.relu(1 - (v * F.normalize(ep)).sum(1)).mean()
        apart = F.relu((v[r] * F.normalize(en)).sum(1) - c['margin']).sum() / (B * N) * c['negative_weight']
        lam, l2 = c['embedding_regularizer'], 0.0
        for k in EMBEDDINGS:                                                # the gradient of lambda / 2 |W|^2
            l2 = l2 + P[k].detach().norm() ** 2
            torch.mul(P[k].detach(), lam, out=P[k].grad)
        for k in ('Wk', 'bk', 'Wv'):
            P[k].grad.zero_()
        (close + apart).backward()
        P['user'].grad.index_add_(0, users, eu.grad)
        P['hist'].grad.index_add_(0, items, h.grad)
        P['item'].grad.index_add_(0, pos, ep.grad)
        P['item'].grad.index_add_(0, active, en.grad)
        return torch.stack([(close + apart).detach() + 0.5 * lam * l2, close.detach(), apart.detach()])

    def clip(self):
        """torch.nn.utils.clip_grad_norm_ over all parameters."""
        norm = torch.stack([p.grad.norm() for p in self.P.values()]).norm()
        coef = (self.cfg['max_gradient_norm'] / (norm + 1e-6)).clamp(max=1.0)
        for p in self.P.values():
            p.grad.mul_(coef)
        return norm

    @torch.no_grad()
    def ranking_vectors(self, users, items=None, block=8192):
        """v_u for the users and normalize(e_i) for the items (all if None); scores are their dot products."""
        P = self.P
        U = []
        for a in range(0, len(users), block):
            u = users[a:a + block]
            rows, it, keep, n = self.histories(u)
            U.append(self.user_vectors(P['user'][u], P['hist'][it], rows, keep, n))
        return torch.cat(U), F.normalize(P['item'] if items is None else P['item'][items]).detach()

    def state(self):
        return {k: p.detach().cpu().clone() for k, p in self.P.items()}

    @torch.no_grad()
    def load(self, state):
        for k, p in self.P.items():
            p.copy_(state[k])


# ---------- BSPM-EM

def item_classes(train_u, train_i, n_users, n_items):
    """Class of every item, where two items share a class exactly if the same users have them, and one item per
    class. Candidate classes come from two random 64-bit sums per item; every member is then compared with its
    representative user by user."""
    u, i = np.asarray(train_u, np.int64), np.asarray(train_i, np.int64)
    order = np.lexsort((u, i))
    u, i = u[order], i[order]
    deg = np.bincount(i, minlength=n_items)
    word = np.random.default_rng(20261222).integers(0, 1 << 63, size=(2, n_users), dtype=np.uint64)
    start = np.r_[0, np.cumsum(deg)]
    sums = np.zeros((3, n_items), dtype=np.uint64)
    for r in range(2):                                                      # sums modulo 2^64 from cumulative sums
        c = np.r_[np.uint64(0), np.cumsum(word[r][u], dtype=np.uint64)]
        sums[r] = c[start[1:]] - c[start[:-1]]
    sums[2] = deg.astype(np.uint64)
    by = np.lexsort(sums)
    new = np.r_[True, (sums[:, by[1:]] != sums[:, by[:-1]]).any(0)]
    label = np.empty(n_items, dtype=np.int64)
    label[by] = np.cumsum(new) - 1
    rep = np.full(int(new.sum()), n_items, dtype=np.int64)
    np.minimum.at(rep, label, np.arange(n_items))                           # the first item of each class
    at = np.arange(len(u)) - start[i]
    if not (np.array_equal(deg[rep[label]], deg) and np.array_equal(u[start[rep[label[i]]] + at], u)):
        raise SystemExit('two items with different users got the same class')
    return label, rep


def components(train_u, train_i, n_users, n_items):
    """Component label of every user and item of the training graph (the smallest user index in it; an item
    without a user keeps a label of its own)."""
    u, i = np.asarray(train_u, np.int64), np.asarray(train_i, np.int64)
    lu, li = np.arange(n_users, dtype=np.int64), np.arange(n_items, dtype=np.int64) + n_users
    while True:
        before = lu.copy()
        np.minimum.at(li, i, lu[u])
        np.minimum.at(lu, u, li[i])
        lu = lu[lu]                                                         # labels are user indices: jump
        if np.array_equal(before, lu):
            np.minimum.at(li, i, lu[u])
            return lu, li


class BSPM:
    """The training matrix over item classes on one device, in float64, and the operators G and K."""

    def __init__(self, train_u, train_i, n_users, n_items, device='cpu'):
        self.dev, self.n_users, self.n_items = torch.device(device), int(n_users), int(n_items)
        u, i = np.asarray(train_u, np.int64), np.asarray(train_i, np.int64)
        label, rep = item_classes(u, i, n_users, n_items)
        self.du = np.bincount(u, minlength=n_users).astype(np.float64)
        di = np.bincount(i, minlength=n_items).astype(np.float64)[rep]
        if self.du.min() < 1 or di.min() < 1:
            raise SystemExit('a user or an item without a training pair')
        size = np.bincount(label).astype(np.float64)
        one = np.zeros(n_items, dtype=bool)
        one[rep] = True
        cu, cc = u[one[i]], label[i[one[i]]]                                # the pairs of the representatives
        self.n_classes, self.nnz = len(rep), len(cu)

        def t(x):
            return torch.from_numpy(x).to(self.dev)

        def sparse(rows, cols, shape):
            m = torch.sparse_coo_tensor(t(np.stack([rows, cols])), torch.ones(len(rows), dtype=torch.float64, device=self.dev), shape)
            return m.coalesce().to_sparse_csr()
        self.M, self.Mt = sparse(cu, cc, (n_users, len(rep))), sparse(cc, cu, (len(rep), n_users))
        self.label, self.iu = t(label), t(self.du ** -0.5).unsqueeze(1)
        self.id, self.wG, self.wK = (t(x).unsqueeze(1) for x in (di ** -0.5, size / di, size / np.sqrt(di)))

    def _op(self, X, w):
        return self.iu * (self.M @ (w * (self.Mt @ (self.iu * X))))

    def G(self, X):
        """N N^T X for X (users x columns)."""
        return self._op(X, self.wG)

    def K(self, X):
        """N D_I^1/2 N^T X."""
        return self._op(X, self.wK)

    def class_scores(self, users, U, cfg=BSPM_EM):
        """Scores of the users (indices of R's rows) for every item class, classes x users, float64."""
        beta, T = cfg['idl_beta'], cfg['T_s']
        c = [(-T) ** j / math.factorial(j) for j in range(5)]
        users = torch.as_tensor(users, dtype=torch.int64, device=self.dev)
        root = 1.0 / self.iu[users].T                                       # sqrt(d_u), 1 x users
        E = torch.zeros(self.n_users, len(users), dtype=torch.float64, device=self.dev)
        E[users, torch.arange(len(users), device=self.dev)] = 1.0
        Z = (U @ U[users].T) * root
        Y, E = self.K(Z), self.K(E) * root
        W = c[4] * E
        for j in (3, 2, 1, 0):
            W = self.G(W) + beta * c[j + 1] * Y + c[j] * E
        return self.Mt @ (self.iu * (beta * c[0] * Z)) + self.id * (self.Mt @ (self.iu * W))

    def scores(self, users, U, cfg=BSPM_EM):
        """users x items, float32; items of one class share one value."""
        return self.class_scores(users, U, cfg).float().T[:, self.label]


def lanczos(op, start, k, tol, device, step=500, max_basis=8000, deflate=None):
    """The k largest eigenpairs of the symmetric operator op (columns to columns) on the coordinates where the
    vector start is not zero, which op must map to themselves: Lanczos in float64 with full
    reorthogonalisation (two passes), extended by step vectors until the residual of each of the k pairs is
    at most tol. deflate: orthonormal columns kept out of the basis.
    Returns values (descending), vectors, residual norms and the basis size."""
    n = len(start)
    chunks, alpha, beta = [], [], []

    def orthogonalise(w):
        for _ in range(2):
            if deflate is not None:
                w = w - deflate @ (deflate.T @ w)
            for a, C in enumerate(chunks):
                m = min(step, len(alpha) - a * step)
                if m > 0:
                    w = w - C[:m].T @ (C[:m] @ w)
        return w
    support = start != 0
    limit = min(max_basis, int(support.sum()) - (0 if deflate is None else deflate.shape[1]))
    g = torch.Generator().manual_seed(1)
    q = orthogonalise(start)
    q = q / q.norm()
    while True:
        j = len(alpha)
        if j % step == 0:
            chunks.append(torch.empty(step, n, dtype=torch.float64, device=device))
        chunks[-1][j % step] = q
        w = op(q.unsqueeze(1)).squeeze(1)
        alpha.append(float(q @ w))
        w = orthogonalise(w)
        b = float(w.norm())
        m = len(alpha)
        full = m >= limit
        if b < 1e-13 and not full:                                          # an invariant subspace: go on elsewhere
            b, w = 0.0, orthogonalise(torch.randn(n, dtype=torch.float64, generator=g).to(device) * support)
            q = w / w.norm()
        elif not full:
            q = w / b
        beta.append(b)
        if (m % step == 0 and m >= 2 * k) or full:
            T = torch.diag(torch.tensor(alpha, dtype=torch.float64)) + torch.diag(torch.tensor(beta[:-1], dtype=torch.float64), 1)
            val, vec = torch.linalg.eigh((T + torch.triu(T, 1).T).to(device))
            val, vec = val.flip(0)[:k], vec.flip(1)[:, :k]
            bound = float((b * vec[-1].abs()).max())
            if bound <= tol / 2 or full:
                X = sum(C[:min(step, m - a * step)].T @ vec[a * step:(a + 1) * step] for a, C in enumerate(chunks))
                res = torch.cat([(op(X[:, r:r + 64]) - X[:, r:r + 64] * val[r:r + 64]).norm(dim=0) for r in range(0, k, 64)])
                if float(res.max()) <= tol:
                    return val, X, res, m
                if full:
                    raise SystemExit('Lanczos: residual %.1e after %d vectors' % (float(res.max()), m))
