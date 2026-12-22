"""LightGCN re-implementation and ranking utilities for the Gowalla measured-c experiment.

Design Section 6. A PyTorch re-implementation of the official TensorFlow 1 code
(kuandeng/LightGCN at b067ec05, pinned in pilot_data/recommendation/lightgcn_sources.json).
The official files are the reference for every default; no code is copied from them
(neither the official repository nor the PyTorch port has a licence).

Defaults taken from the pinned code:
  adjacency  D^-1/2 A D^-1/2 of the user-item bipartite graph, no self-loops (adj_type 'pre')
  layers     final embedding = mean of layers 0..K (K = 0 is MF-BPR)
  init       normal, standard deviation 0.01, for user and item embeddings
  loss       mean softplus(-(s_pos - s_neg)) + decay * l2 / batch_size, where l2 = sum of the
             squared layer-0 embeddings of the batch's users, positives and negatives / 2
             (tf.nn.l2_loss) and batch_size is the nominal batch size
  optimiser  Adam (lr 0.001); TF1 places epsilon slightly differently, which matters only
             for near-zero second moments
  sampler    per batch, batch_size distinct users drawn uniformly from users with training
             items; per user one uniform training positive and one negative drawn uniformly
             from all items and redrawn while it is a training item of the user;
             n_train // batch_size + 1 batches per epoch
Randomness is keyed: initialisation by the seed, each epoch's sampler by (seed, epoch), so a
resumed run draws the same batches.
"""
import numpy as np
import torch
import torch.nn.functional as F

import gowalla_common as G

TIE_BITS = 21                      # 2^21 > 1,280,969 locations
TIE_MUL = 1 << TIE_BITS
SEG_MUL = 1 << 32


def setup_torch():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def norm_adj(n_users, n_items, u, i, device):
    """D^-1/2 A D^-1/2 (users first, then items), CSR on device. Pairs must be distinct."""
    n = n_users + n_items
    u = np.asarray(u, dtype=np.int64)
    i = np.asarray(i, dtype=np.int64) + n_users
    rows = np.concatenate([u, i])
    cols = np.concatenate([i, u])
    deg = np.bincount(rows, minlength=n).astype(np.float64)
    dinv = np.zeros(n)
    dinv[deg > 0] = deg[deg > 0] ** -0.5
    vals = (dinv[rows] * dinv[cols]).astype(np.float32)
    A = torch.sparse_coo_tensor(torch.from_numpy(np.stack([rows, cols])), torch.from_numpy(vals), (n, n))
    return A.coalesce().to_sparse_csr().to(device)


class SymSpMM(torch.autograd.Function):
    """A @ X for a symmetric sparse A, whose backward is A @ G."""

    @staticmethod
    def forward(ctx, A, X):
        ctx.A = A
        return A @ X

    @staticmethod
    def backward(ctx, grad):
        return None, ctx.A @ grad


class LightGCN(torch.nn.Module):
    def __init__(self, n_users, n_items, K, seed, dim=64, device='cpu'):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        E = torch.empty(n_users + n_items, dim).normal_(0.0, 0.01, generator=g)
        self.E = torch.nn.Parameter(E.to(device))
        self.n_users, self.n_items, self.K = n_users, n_items, int(K)

    def final(self, A):
        if self.K == 0:
            return self.E
        X = acc = self.E
        for _ in range(self.K):
            X = SymSpMM.apply(A, X)
            acc = acc + X
        return acc / (self.K + 1)

    def loss(self, A, u, p, n, batch_size, decay):
        Fe = self.final(A)
        nu = self.n_users
        eu, ep, en = Fe[u], Fe[nu + p], Fe[nu + n]
        mf = F.softplus(-((eu * ep).sum(1) - (eu * en).sum(1))).mean()
        E0 = self.E
        l2 = 0.5 * (E0[u].square().sum() + E0[nu + p].square().sum() + E0[nu + n].square().sum())
        emb = decay * l2 / batch_size
        return mf + emb, mf.detach(), emb.detach()


class Sampler:
    def __init__(self, n_users, n_items, train_u, train_i, batch_size, seed):
        self.indptr, self.indices = G.csr(train_u, train_i, n_users)
        self.deg = np.diff(self.indptr)
        self.exist = np.flatnonzero(self.deg > 0)
        self.keys = np.sort(np.asarray(train_u, np.int64) * n_items + np.asarray(train_i, np.int64))
        self.n_items, self.B, self.seed = n_items, int(batch_size), int(seed)
        self.n_batch = len(self.keys) // self.B + 1
        if (self.deg >= n_items).any():
            raise ValueError('a user has every item as a training item')

    def is_train(self, u, j):
        k = u * self.n_items + j
        pos = np.searchsorted(self.keys, k)
        return (pos < len(self.keys)) & (self.keys[np.minimum(pos, len(self.keys) - 1)] == k)

    def batches(self, epoch):
        r = np.random.default_rng([self.seed, int(epoch), 11])
        B, ex = self.B, self.exist
        for _ in range(self.n_batch):
            if B <= len(ex):
                users = ex[r.choice(len(ex), size=B, replace=False)]
            else:
                users = ex[r.integers(0, len(ex), size=B)]
            pos = self.indices[self.indptr[users] + (r.random(B) * self.deg[users]).astype(np.int64)]
            neg = r.integers(0, self.n_items, size=B)
            bad = self.is_train(users, neg)
            while bad.any():
                neg[bad] = r.integers(0, self.n_items, size=int(bad.sum()))
                bad[bad] = self.is_train(users[bad], neg[bad])
            yield users, pos, neg


def ordered_u32(x):
    """float32 tensor -> int64 in [0, 2^32), strictly order-preserving for distinct floats.
    Callers add 0.0 first so that -0.0 and +0.0 map to the same value."""
    i = x.contiguous().view(torch.int32).to(torch.int64)
    return torch.where(i >= 0, i + (1 << 31), (1 << 31) - 1 - (i & 0x7FFFFFFF))


def topk_tiekey(S, key, excl, k=G.TOPK):
    """Top-k columns of S per row: score descending, exact float32 ties by ascending key;
    columns with excl True are not ranked. S (B x n) float32, key (n,) int64, excl (B x n) bool."""
    comp = ordered_u32(S + 0.0) * TIE_MUL + (TIE_MUL - 1 - key)
    comp = comp.masked_fill(excl, -1)
    return torch.topk(comp, k, dim=1, sorted=True).indices


def rows_for(indptr, indices, qs, col_of=None):
    """(row, col) numpy arrays of the CSR rows qs (renumbered 0..len(qs)-1); with col_of,
    items are mapped to view columns and items outside the view (col_of < 0) are dropped."""
    qs = np.asarray(qs, dtype=np.int64)
    starts = indptr[qs]
    lens = indptr[qs + 1] - starts
    rows = np.repeat(np.arange(len(qs)), lens)
    offs = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    cols = indices[offs + np.arange(int(lens.sum()))]
    if col_of is not None:
        cols = col_of[cols]
        keep = cols >= 0
        rows, cols = rows[keep], cols[keep]
    return rows, np.asarray(cols, dtype=np.int64)


def rows_from_csr(indptr, indices, a, b, col_of=None, device='cpu'):
    """rows_for for the contiguous rows a..b-1, as tensors on device."""
    rows, cols = rows_for(indptr, indices, np.arange(a, b), col_of)
    return torch.from_numpy(rows).to(device), torch.from_numpy(cols).to(device)


def dense_mask(B, n, rows, cols, device):
    m = torch.zeros(B, n, dtype=torch.bool, device=device)
    m[rows, cols] = True
    return m


@torch.no_grad()
def evaluate_topk(user_emb, item_emb, view_key, pos_csr, mask_csr, col_of, device, block=2048, k=G.TOPK):
    """Recall@k and NDCG@k (official definitions) of every query with >= 1 positive, ranking the
    view's items with the query's mask items excluded. user_emb (Q x d) rows = queries; item_emb
    (n x d) rows = view columns; col_of maps space items to view columns (-1 outside)."""
    Q = user_emb.shape[0]
    n = item_emb.shape[0]
    tops = np.zeros((Q, k), dtype=np.int64)
    for a in range(0, Q, block):
        b = min(Q, a + block)
        S = user_emb[a:b] @ item_emb.T
        mr, mc = rows_from_csr(mask_csr[0], mask_csr[1], a, b, col_of, device)
        excl = dense_mask(b - a, n, mr, mc, device)
        tops[a:b] = topk_tiekey(S, view_key, excl, k).cpu().numpy()
    pi, px = pos_csr
    pcols = col_of[px] if col_of is not None else px
    if (pcols < 0).any():
        raise ValueError('a positive outside the evaluated view')
    recall, ndcg, _ = G.topk_metrics(tops, pi, pcols, k)
    has = np.diff(pi) > 0
    return float(np.mean(recall[has])), float(np.mean(ndcg[has])), int(has.sum())
