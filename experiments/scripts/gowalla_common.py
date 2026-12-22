"""Shared constants and helpers for the Gowalla measured-c experiment (numpy only).

Design: experiments/MEASURED_C_GOWALLA_DESIGN.md, fixed 2026-12-08. Section numbers in the
comments refer to that document.

Index spaces
  target   users 0..107,091 (SNAP user ids, ascending), locations 0..1,280,968 (SNAP
           location ids, ascending). E2 models live here.
  release  LightGCN's remap ids: users 0..29,857, items 0..40,980. E1 and the gate live
           here. Query q is release user q; its target index is query_target[q].
"""
import hashlib
import json
import os

import numpy as np

SEED = 20261208                                   # the design seed (Sections 2, 4, 8)
STREAM_VALID, STREAM_TIEKEY, STREAM_CHECKS, STREAM_TIMING = 0, 1, 2, 3   # streams of SEED

SNAP_NAME = 'loc-gowalla_totalCheckins.txt.gz'
SNAP_SHA256 = 'c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0'
SNAP_BYTES = 105470044
SNAP_URL = 'https://snap.stanford.edu/data/' + SNAP_NAME
LIGHTGCN_COMMIT = 'b067ec05f16a24e0e1efe63cd82385f0c469af20'
RELEASE_URL = 'https://raw.githubusercontent.com/kuandeng/LightGCN/' + LIGHTGCN_COMMIT + '/Data/gowalla/'
RELEASE_SHA256 = {   # ScopeCard card tool/library/cards/gowalla.json, benchmark.files_sha256
    'item_list.txt': '6b186f92890cc3f0c15a6dae5d6285f125a302bb8c5ea0cd9a16cf9c16347139',
    'test.txt': '099a2a73924e4b754dc6efd730d764f492321b53c38eb93298850c83acf57be3',
    'train.txt': '7244696fdeb23911319cf7b689f2e15a3c4c92549c873a5677b44e3f13cc3e62',
    'user_list.txt': '5344c4d0deef610e1f148f23ad216a0db03b36f88834cd39a06786a672c5f5a1',
}
EXPECT = {   # Section 2, the source audit and the card (W to 6 decimals)
    'records': 6442892, 'users': 107092, 'locations': 1280969, 'pairs': 3981334,
    'rel_users': 29858, 'rel_items': 40981, 'rel_pairs': 1027370, 'rel_train': 810128, 'rel_test': 217242,
    'U_locations': 1239988, 'W_rule': 0.968008,
    'W_mean': 0.968032, 'W_min': 0.967987, 'W_median': 0.968022, 'W_max': 0.968757,
}
ROLE_EXTRA, ROLE_TRAIN, ROLE_VALID, ROLE_TEST = 0, 1, 2, 3
ROLE_NAMES = {ROLE_EXTRA: 'extra', ROLE_TRAIN: 'bench_train', ROLE_VALID: 'bench_valid', ROLE_TEST: 'bench_test'}
VALID_FRACTION = 0.10
DEG_BINS = ((1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, None))   # S2
NBINS = len(DEG_BINS)
NCELL = 180 * 360          # 1 x 1 degree cells (S1, home cells)
TOPK = 20

TARGET_ARRAYS = ('user_snap', 'loc_snap', 'loc_lat', 'loc_lon', 'loc_ncoord', 'loc_valid', 'loc_cell',
                 'loc_coordid', 'loc_rel', 'user_rel', 'query_target', 'query_home_cell',
                 'pair_user', 'pair_loc', 'pair_role')


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def sha256_files(paths):
    """{basename: sha256} for code provenance (there is no git repository)."""
    return {os.path.basename(p): sha256_file(p) for p in sorted(paths)}


def rng(stream, *extra):
    """numpy Generator for one stream of the design seed."""
    return np.random.default_rng([SEED, stream, *extra])


def tie_key(n_locations):
    """Section 4: one fixed random permutation of all target location ids. key[l] is
    location l's place; among exactly tied scores the smaller key ranks first."""
    return rng(STREAM_TIEKEY).permutation(n_locations).astype(np.int64)


def deg_bin(deg):
    """S2 bin index 0..7 of training degrees >= 1."""
    deg = np.asarray(deg)
    if deg.size and deg.min() < 1:
        raise ValueError('degree 0 has no S2 bin')
    edges = np.array([lo for lo, _ in DEG_BINS])
    return (np.searchsorted(edges, deg, side='right') - 1).astype(np.int8)


def coord_valid(lat, lon):
    """Acceptance check 7: invalid = |lat| > 90, |lon| > 180, exactly (0, 0), or not finite."""
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    return (np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
            & ~((lat == 0) & (lon == 0)))


def cell_of(lat, lon, valid):
    """1 x 1 degree cell id (latitude and longitude rounded down); -1 where invalid."""
    la = np.clip(np.floor(np.where(valid, lat, 0.0)), -90, 89).astype(np.int64)    # lat 90 -> top row
    lo = np.clip(np.floor(np.where(valid, lon, 0.0)), -180, 179).astype(np.int64)  # lon 180 -> last column
    return np.where(valid, (la + 90) * 360 + (lo + 180), -1).astype(np.int64)


def csr(rows, cols, n_rows):
    """Row-sorted CSR (indptr, indices) of (row, col) pairs; columns ascending within rows."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    order = np.lexsort((cols, rows))
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n_rows), out=indptr[1:])
    return indptr, cols[order]


def save_array(out_dir, name, arr):
    np.save(os.path.join(out_dir, name + '.npy'), np.ascontiguousarray(arr), allow_pickle=False)


def write_json(path, obj):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write('\n')


def load_target(target_dir):
    T = {k: np.load(os.path.join(target_dir, k + '.npy'), allow_pickle=False) for k in TARGET_ARRAYS}
    with open(os.path.join(target_dir, 'summary.json'), encoding='utf-8') as f:
        T['summary'] = json.load(f)
    T['n_users'] = int(T['user_snap'].shape[0])
    T['n_locs'] = int(T['loc_snap'].shape[0])
    T['n_queries'] = int(T['query_target'].shape[0])
    T['files_sha256'] = sha256_file(os.path.join(target_dir, 'target_files.sha256'))
    return T


def build_space(T, kind):
    """Index space, training graph and per-query item sets for one kind of run.

    kind 'gate': release space, the release's full training file (official protocol).
    kind 'E1'  : release space, bench_train.
    kind 'E2'  : target space, bench_train + extra.
    Per-query CSRs (rows = queries 0..Q-1, columns = items of this space):
      test        the release test pairs (positives of every estimand; the gate's test set)
      valid       bench_valid (model selection in E1 and E2)
      known       every R pair of the query user that this space can express
                  (E1/gate: R within O = the release pairs; E2: all of R)
      train_known the query user's training items (masked in validation and gate tests)
    """
    pu = T['pair_user'].astype(np.int64)
    pl = T['pair_loc'].astype(np.int64)
    role = T['pair_role']
    Q = T['n_queries']
    user_rel = T['user_rel'].astype(np.int64)
    loc_rel = T['loc_rel'].astype(np.int64)
    if kind in ('gate', 'E1'):
        inrel = (user_rel[pu] >= 0) & (loc_rel[pl] >= 0)           # the release pairs (check 3)
        u, i, r = user_rel[pu[inrel]], loc_rel[pl[inrel]], role[inrel]
        n_users, n_items = Q, int(loc_rel.max()) + 1
        item_loc = np.empty(n_items, dtype=np.int64)
        item_loc[loc_rel[loc_rel >= 0]] = np.flatnonzero(loc_rel >= 0)
        q_user = np.arange(Q, dtype=np.int64)
        qu, qi, qr = u, i, r
        o_items = np.arange(n_items, dtype=np.int64)
        train_roles = (ROLE_TRAIN, ROLE_VALID) if kind == 'gate' else (ROLE_TRAIN,)
    elif kind == 'E2':
        u, i, r = pu, pl, role
        n_users, n_items = T['n_users'], T['n_locs']
        item_loc = np.arange(n_items, dtype=np.int64)
        q_user = T['query_target'].astype(np.int64)
        isq = user_rel[pu] >= 0
        qu, qi, qr = user_rel[pu[isq]], pl[isq], role[isq]
        o_items = np.flatnonzero(loc_rel >= 0).astype(np.int64)
        train_roles = (ROLE_TRAIN, ROLE_EXTRA)
    else:
        raise ValueError(kind)
    tr = np.isin(r, train_roles)
    qtr = np.isin(qr, train_roles)
    S = {'kind': kind, 'n_users': int(n_users), 'n_items': int(n_items), 'n_queries': Q,
         'train_u': u[tr], 'train_i': i[tr], 'q_user': q_user, 'item_loc': item_loc, 'o_items': o_items,
         'region': (loc_rel[item_loc] < 0).astype(np.int8)}
    S['test'] = csr(qu[qr == ROLE_TEST], qi[qr == ROLE_TEST], Q)
    S['valid'] = csr(qu[qr == ROLE_VALID], qi[qr == ROLE_VALID], Q)
    S['known'] = csr(qu, qi, Q)
    S['train_known'] = csr(qu[qtr], qi[qtr], Q)
    S['train_degree'] = np.bincount(S['train_i'], minlength=n_items).astype(np.int64)
    return S


def topk_metrics(top, pos_indptr, pos_indices, k=TOPK):
    """Recall@k and NDCG@k as in the official LightGCN evaluator (binary gains, ideal DCG
    over min(|P|, k) positions), from top-k lists (rows = queries, items of one space).
    Returns recall, ndcg (nan for a query without positives) and the hit matrix."""
    Q = top.shape[0]
    hits = np.zeros((Q, k), dtype=bool)
    for q in range(Q):
        p = pos_indices[pos_indptr[q]:pos_indptr[q + 1]]
        if len(p):
            hits[q] = np.isin(top[q, :k], p)
    npos = np.diff(pos_indptr)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = np.cumsum(disc)
    has = npos > 0
    recall = np.full(Q, np.nan)
    ndcg = np.full(Q, np.nan)
    recall[has] = hits[has].sum(1) / npos[has]
    ndcg[has] = (hits[has] * disc).sum(1) / idcg[np.minimum(npos[has], k) - 1]
    return recall, ndcg, hits
