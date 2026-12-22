"""Build the declared target population of the Gowalla measured-c experiment.

Design Section 2 (experiments/MEASURED_C_GOWALLA_DESIGN.md, fixed 2026-12-08):
  universe  the SNAP check-ins as distinct (user, location) pairs R
  regions   O = the release's 40,981 locations, U = every other SNAP location
  queries   the 29,858 release users; positives = the release's test pairs
  roles     bench_test; bench_valid = a random 10% of the release training pairs (seed
            20261208), a pair being returned to training whenever its removal would leave a
            release user or location without a training pair; bench_train = the rest of the
            release training pairs; extra = R minus the release
  coords    a location's coordinate is its most frequent (lat, lon); ties to the smallest
Writes the arrays of gowalla_common.TARGET_ARRAYS (.npy), summary.json (counts and the
composition table, floats to 12 significant digits) and target_files.sha256. Nothing time-,
path- or platform-dependent is written, so a rebuild is byte-identical (acceptance check 8).
The checks: accept_gowalla_target.py.

usage: python -I build_gowalla_target.py <loc-gowalla_totalCheckins.txt.gz> <release dir> <out dir>
"""
import gzip
import os
import sys
from array import array

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gowalla_common as G  # noqa: E402


def read_snap(path):
    users, locs, lats, lons = array('q'), array('q'), array('d'), array('d')
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            p = line.split()
            if len(p) != 5:
                raise ValueError('SNAP line %d: expected 5 fields' % n)
            users.append(int(p[0]))
            lats.append(float(p[2]))
            lons.append(float(p[3]))
            locs.append(int(p[4]))
    return (np.frombuffer(users, dtype=np.int64), np.frombuffer(locs, dtype=np.int64),
            np.frombuffer(lats, dtype=np.float64), np.frombuffer(lons, dtype=np.float64))


def read_list(path):
    """SNAP id per release id from user_list.txt / item_list.txt ('org_id remap_id')."""
    with open(path, encoding='utf-8') as f:
        if f.readline().split() != ['org_id', 'remap_id']:
            raise ValueError(path + ': unexpected header')
        rows = [line.split() for line in f if line.strip()]
    if any(len(r) != 2 for r in rows):
        raise ValueError(path + ': expected two columns')
    org = np.array([int(r[0]) for r in rows], dtype=np.int64)
    remap = np.array([int(r[1]) for r in rows], dtype=np.int64)
    if not np.array_equal(np.sort(remap), np.arange(len(remap))):
        raise ValueError(path + ': remap ids are not 0..n-1')
    out = np.empty(len(remap), dtype=np.int64)
    out[remap] = org
    return out


def read_split(path):
    us, its = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            u = int(p[0])
            for x in p[1:]:
                us.append(u)
                its.append(int(x))
    return np.array(us, dtype=np.int64), np.array(its, dtype=np.int64)


def find(sorted_keys, keys):
    """Positions of keys in sorted_keys; raises if any is absent."""
    pos = np.searchsorted(sorted_keys, keys)
    ok = (pos < len(sorted_keys)) & (sorted_keys[np.minimum(pos, len(sorted_keys) - 1)] == keys)
    if not ok.all():
        raise SystemExit('%d keys absent' % int((~ok).sum()))
    return pos


def dist(x):
    x = np.asarray(x)
    return {'n': int(x.size), 'mean': float(x.mean()), 'median': float(np.median(x)),
            'p10': float(np.percentile(x, 10)), 'p90': float(np.percentile(x, 90)),
            'max': float(x.max()), 'share_1': float(np.mean(x == 1)), 'share_0': float(np.mean(x == 0))}


def round_floats(x, digits=12):
    """Floats to 12 significant digits: a last-bit difference between two machines' sums cannot
    then change summary.json (the arrays hold no computed floats)."""
    if isinstance(x, dict):
        return {k: round_floats(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [round_floats(v, digits) for v in x]
    return float('%.*g' % (digits, x)) if isinstance(x, float) else x


def main(snap_path, rel_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    summ = {'design': 'MEASURED_C_GOWALLA_DESIGN.md, fixed 2026-12-08', 'seed': G.SEED}

    # ---- inputs (fail early: everything below depends on them)
    snap_sha, snap_bytes = G.sha256_file(snap_path), os.path.getsize(snap_path)
    rel_sha = {k: G.sha256_file(os.path.join(rel_dir, k)) for k in sorted(G.RELEASE_SHA256)}
    summ['inputs'] = {'snap': {'name': G.SNAP_NAME, 'sha256': snap_sha, 'bytes': snap_bytes,
                               'url': G.SNAP_URL},
                      'release': {'url': G.RELEASE_URL, 'sha256': rel_sha}}
    if snap_sha != G.SNAP_SHA256 or snap_bytes != G.SNAP_BYTES:
        raise SystemExit('snapshot sha256 or size differs from the design')
    bad = [k for k, v in rel_sha.items() if v != G.RELEASE_SHA256[k]]
    if bad:
        raise SystemExit('release files differ from the card: %s' % bad)

    # ---- universe: distinct pairs
    cu, cl, clat, clon = read_snap(snap_path)
    if not (np.isfinite(clat).all() and np.isfinite(clon).all()):
        raise SystemExit('non-finite coordinate in the snapshot')
    n_records = len(cu)
    user_snap, u_idx = np.unique(cu, return_inverse=True)
    del cu
    loc_snap, l_idx = np.unique(cl, return_inverse=True)
    del cl
    n_users, n_locs = len(user_snap), len(loc_snap)
    u_idx = u_idx.astype(np.int64)
    u_idx *= n_locs
    u_idx += l_idx
    pkey = np.unique(u_idx)
    del u_idx
    pair_user = (pkey // n_locs).astype(np.int32)
    pair_loc = (pkey % n_locs).astype(np.int32)
    n_pairs = len(pkey)
    summ['universe'] = {'records': int(n_records), 'users': int(n_users), 'locations': int(n_locs),
                        'pairs': int(n_pairs)}

    # ---- coordinates (check 7): most frequent (lat, lon) per location, ties to the smallest pair
    order = np.lexsort((clon, clat, l_idx))
    ls, las, los = l_idx[order], clat[order], clon[order]
    del order, l_idx, clat, clon                          # this is the memory peak of the build
    new = np.empty(len(ls), dtype=bool)
    new[0] = True
    new[1:] = (ls[1:] != ls[:-1]) | (las[1:] != las[:-1]) | (los[1:] != los[:-1])
    starts = np.flatnonzero(new)
    counts = np.diff(np.append(starts, len(ls)))
    run_l = ls[starts]
    loc_ncoord = np.bincount(run_l, minlength=n_locs).astype(np.int32)
    lfirst = np.flatnonzero(np.r_[True, run_l[1:] != run_l[:-1]])
    if not np.array_equal(run_l[lfirst], np.arange(n_locs)):
        raise SystemExit('a location without check-ins')
    maxc = np.maximum.reduceat(counts, lfirst)
    top = np.flatnonzero(counts == maxc[run_l])
    _, first = np.unique(run_l[top], return_index=True)
    pick = starts[top[first]]
    loc_lat, loc_lon = las[pick].copy(), los[pick].copy()
    del ls, las, los, new, starts, counts, run_l, lfirst, maxc, top, first, pick
    loc_valid = G.coord_valid(loc_lat, loc_lon)
    loc_cell = G.cell_of(loc_lat, loc_lon, loc_valid)
    corder = np.lexsort((loc_lon, loc_lat))
    a, b = loc_lat[corder], loc_lon[corder]
    cnew = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
    loc_coordid = np.empty(n_locs, dtype=np.int32)
    loc_coordid[corder] = np.cumsum(cnew) - 1
    n_coord = int(loc_coordid.max()) + 1
    summ['coordinates'] = {
        'rule': 'most frequent (lat, lon) among the location\'s check-ins; ties to the smallest pair',
        'invalid_rule': '|lat| > 90, |lon| > 180 or exactly (0, 0)',
        'locations_with_more_than_one_coordinate': int((loc_ncoord > 1).sum()),
        'locations_with_invalid_coordinate': int((~loc_valid).sum()),
        'distinct_coordinates': n_coord, 'cells_used': int(len(np.unique(loc_cell[loc_valid])))}

    # ---- release identity (check 3)
    rel_user_snap = read_list(os.path.join(rel_dir, 'user_list.txt'))
    rel_item_snap = read_list(os.path.join(rel_dir, 'item_list.txt'))
    query_target = find(user_snap, rel_user_snap).astype(np.int64)
    item_target = find(loc_snap, rel_item_snap).astype(np.int64)
    if len(np.unique(query_target)) != len(query_target) or len(np.unique(item_target)) != len(item_target):
        raise SystemExit('two release ids map to one SNAP id')
    Q, n_rel_items = len(query_target), len(item_target)
    user_rel = np.full(n_users, -1, dtype=np.int32)
    user_rel[query_target] = np.arange(Q)
    loc_rel = np.full(n_locs, -1, dtype=np.int32)
    loc_rel[item_target] = np.arange(n_rel_items)
    tr_u, tr_i = read_split(os.path.join(rel_dir, 'train.txt'))
    te_u, te_i = read_split(os.path.join(rel_dir, 'test.txt'))
    tr_key = query_target[tr_u] * n_locs + item_target[tr_i]
    te_key = query_target[te_u] * n_locs + item_target[te_i]
    if len(np.unique(tr_key)) != len(tr_key) or len(np.unique(te_key)) != len(te_key):
        raise SystemExit('a duplicated release pair')
    if len(np.intersect1d(tr_key, te_key)):
        raise SystemExit('a pair in both release train and test')
    pos_tr, pos_te = find(pkey, tr_key), find(pkey, te_key)
    rect = (user_rel[pair_user] >= 0) & (loc_rel[pair_loc] >= 0)
    rel_keys = np.union1d(tr_key, te_key)
    induced_exact = bool(int(rect.sum()) == len(rel_keys) and np.array_equal(pkey[rect], rel_keys))
    if not induced_exact:
        raise SystemExit('R restricted to the release rectangle is not the release')
    summ['release'] = {'users': int(Q), 'items': int(n_rel_items), 'train_pairs': int(len(tr_key)),
                       'test_pairs': int(len(te_key)), 'pairs': int(len(rel_keys)),
                       'R_on_release_rectangle_equals_release': induced_exact}
    n_O = int((loc_rel >= 0).sum())
    n_U = n_locs - n_O
    summ['regions'] = {'O': n_O, 'U': n_U, 'W_rule': n_U / n_locs}

    # ---- pair roles (Section 2); bench_valid with back-filling
    pair_role = np.full(n_pairs, G.ROLE_EXTRA, dtype=np.int8)
    pair_role[pos_tr] = G.ROLE_TRAIN
    pair_role[pos_te] = G.ROLE_TEST
    tr_idx = np.flatnonzero(pair_role == G.ROLE_TRAIN)
    n_draw = int(round(G.VALID_FRACTION * len(tr_idx)))
    drawn = tr_idx[G.rng(G.STREAM_VALID).permutation(len(tr_idx))[:n_draw]]
    du = np.bincount(pair_user[tr_idx], minlength=n_users)
    dl = np.bincount(pair_loc[tr_idx], minlength=n_locs)
    moved = []
    for p, uu, ll in zip(drawn.tolist(), pair_user[drawn].tolist(), pair_loc[drawn].tolist()):
        if du[uu] > 1 and dl[ll] > 1:      # removal leaves the user and the location a training pair
            du[uu] -= 1
            dl[ll] -= 1
            moved.append(p)
    pair_role[np.array(moved, dtype=np.int64)] = G.ROLE_VALID
    n_valid = len(moved)
    q_of_pair = user_rel[pair_user].astype(np.int64)
    roles = {G.ROLE_NAMES[r]: int((pair_role == r).sum()) for r in sorted(G.ROLE_NAMES)}
    valid_q = q_of_pair[pair_role == G.ROLE_VALID]
    summ['roles'] = dict(roles, **{
        'valid_drawn': n_draw, 'valid_returned_to_training': n_draw - n_valid,
        'valid_share_of_release_train': n_valid / len(tr_idx),
        'users_with_valid_pair': int(len(np.unique(valid_q))),
        'locations_with_valid_pair': int(len(np.unique(pair_loc[pair_role == G.ROLE_VALID])))})

    # ---- training sets and coverage (check 6)
    tr1 = pair_role == G.ROLE_TRAIN
    tr2 = tr1 | (pair_role == G.ROLE_EXTRA)
    udeg1 = np.bincount(pair_user[tr1], minlength=n_users)
    ldeg1 = np.bincount(pair_loc[tr1], minlength=n_locs)
    udeg2 = np.bincount(pair_user[tr2], minlength=n_users)
    ldeg2 = np.bincount(pair_loc[tr2], minlength=n_locs)
    O, U = loc_rel >= 0, loc_rel < 0
    summ['training_sets'] = {
        'E1_pairs': int(tr1.sum()), 'E1_nodes': int(Q + n_rel_items),
        'E2_pairs': int(tr2.sum()), 'E2_nodes': int(n_users + n_locs),
        'release_users_without_bench_train_pair': int((udeg1[query_target] == 0).sum()),
        'release_locations_without_bench_train_pair': int((ldeg1[O] == 0).sum()),
        'target_users_without_E2_training_pair': int((udeg2 == 0).sum()),
        'target_locations_without_E2_training_pair': int((ldeg2 == 0).sum())}

    # ---- queries: positives and W_q (check 5)
    R_u = np.bincount(pair_user, minlength=n_users)
    RU_u = np.bincount(pair_user[U[pair_loc]], minlength=n_users)
    W = (n_U - RU_u[query_target]) / (n_locs - R_u[query_target])
    npos = np.bincount(q_of_pair[pair_role == G.ROLE_TEST], minlength=Q)
    summ['queries'] = {'n': int(Q), 'positives': int(npos.sum()), 'positives_per_user': dist(npos),
                       'W_q': {'mean': float(W.mean()), 'min': float(W.min()), 'median': float(np.median(W)),
                               'max': float(W.max())}}

    # ---- home cells (Section 8): the cell holding most of the user's E2 training locations
    sel = tr2 & (q_of_pair >= 0) & (loc_cell[pair_loc] >= 0)
    uqc, cnt = np.unique(q_of_pair[sel] * G.NCELL + loc_cell[pair_loc[sel]], return_counts=True)
    qq, cc = uqc // G.NCELL, uqc % G.NCELL
    o2 = np.lexsort((cc, -cnt, qq))
    _, f2 = np.unique(qq[o2], return_index=True)
    query_home_cell = np.full(Q, -1, dtype=np.int64)
    query_home_cell[qq[o2][f2]] = cc[o2][f2]

    # ---- composition table (Section 2)
    comp = {'E2_training_degree': {'O': dist(ldeg2[O]), 'U': dist(ldeg2[U])},
            'U_locations_with_E2_degree_ge_10': int((ldeg2[U] >= 10).sum())}
    has_deg = ldeg2 >= 1
    bins = np.full(n_locs, -1, dtype=np.int64)
    bins[has_deg] = G.deg_bin(ldeg2[has_deg])
    comp['S2_bins'] = {'bins': ['%d' % lo if hi == lo else ('%d+' % lo if hi is None else '%d-%d' % (lo, hi))
                                for lo, hi in G.DEG_BINS],
                       'O': np.bincount(bins[O & has_deg], minlength=G.NBINS).tolist(),
                       'U': np.bincount(bins[U & has_deg], minlength=G.NBINS).tolist()}
    # S1: candidates in the user's cells (cells of its E2 training locations), own R pairs excluded
    nO_cell = np.bincount(loc_cell[O & loc_valid], minlength=G.NCELL)
    nU_cell = np.bincount(loc_cell[U & loc_valid], minlength=G.NCELL)
    loc_all_O = np.bincount(qq, weights=nO_cell[cc], minlength=Q).astype(np.int64)
    loc_all_U = np.bincount(qq, weights=nU_cell[cc], minlength=Q).astype(np.int64)
    allq = (q_of_pair >= 0) & (loc_cell[pair_loc] >= 0)
    kq = q_of_pair[allq] * G.NCELL + loc_cell[pair_loc[allq]]
    pos_k = np.searchsorted(uqc, kq)
    inq = (pos_k < len(uqc)) & (uqc[np.minimum(pos_k, len(uqc) - 1)] == kq)
    regq = U[pair_loc[allq]]
    own_O = np.bincount(q_of_pair[allq][inq & ~regq], minlength=Q)
    own_U = np.bincount(q_of_pair[allq][inq & regq], minlength=Q)
    local_O, local_U = loc_all_O - own_O, loc_all_U - own_U
    tot = local_O + local_U
    comp['S1'] = {'queries_without_valid_training_coordinate': int((query_home_cell < 0).sum()),
                  'cells_per_query': dist(np.bincount(qq, minlength=Q)),
                  'local_candidates_per_query': dist(tot),
                  'U_share_of_local_candidates': dist(local_U[tot > 0] / tot[tot > 0]),
                  'queries_dropped_no_local_O': int((local_O == 0).sum()),
                  'queries_dropped_no_local_U': int((local_U == 0).sum()),
                  'queries_dropped': int(((local_O == 0) | (local_U == 0)).sum())}
    # S3: co-located duplicates
    gsize = np.bincount(loc_coordid, minlength=n_coord)
    gO = np.bincount(loc_coordid[O], minlength=n_coord)
    gU = np.bincount(loc_coordid[U], minlength=n_coord)
    dup = gsize[loc_coordid] > 1
    qsel = q_of_pair >= 0
    qg = np.unique(q_of_pair[qsel] * n_coord + loc_coordid[pair_loc[qsel]])
    gq, gg = qg // n_coord, qg % n_coord
    R_O_q = np.bincount(q_of_pair[qsel & O[pair_loc]], minlength=Q)
    R_U_q = np.bincount(q_of_pair[qsel & U[pair_loc]], minlength=Q)
    dupO = np.bincount(gq, weights=gO[gg], minlength=Q).astype(np.int64) - R_O_q
    dupU = np.bincount(gq, weights=gU[gg], minlength=Q).astype(np.int64) - R_U_q
    inv_group = np.zeros(n_coord, dtype=bool)
    inv_group[loc_coordid[~loc_valid]] = True
    R_inv_q = np.bincount(q_of_pair[qsel & ~loc_valid[pair_loc]], minlength=Q)
    dup_inv = np.bincount(gq[inv_group[gg]], weights=gsize[gg[inv_group[gg]]], minlength=Q).astype(np.int64) - R_inv_q
    comp['S3'] = {'locations_with_colocated_duplicate': {'all': int(dup.sum()), 'O': int((dup & O).sum()),
                                                        'U': int((dup & U).sum()), 'share_all': float(dup.mean())},
                  'largest_colocated_group': int(gsize.max()),
                  'dropped_candidates_per_query': {'O': dist(dupO), 'U': dist(dupU)},
                  'queries_with_dropped_candidates': int(((dupO + dupU) > 0).sum()),
                  'dropped_candidates_at_invalid_coordinates': int(dup_inv.sum())}
    summ['composition'] = comp

    arrays = {'user_snap': user_snap, 'loc_snap': loc_snap, 'loc_lat': loc_lat, 'loc_lon': loc_lon,
              'loc_ncoord': loc_ncoord, 'loc_valid': loc_valid, 'loc_cell': loc_cell,
              'loc_coordid': loc_coordid, 'loc_rel': loc_rel, 'user_rel': user_rel,
              'query_target': query_target, 'query_home_cell': query_home_cell,
              'pair_user': pair_user, 'pair_loc': pair_loc, 'pair_role': pair_role}
    for k in G.TARGET_ARRAYS:
        G.save_array(out_dir, k, arrays[k])
    G.write_json(os.path.join(out_dir, 'summary.json'), round_floats(summ))
    names = sorted([k + '.npy' for k in G.TARGET_ARRAYS] + ['summary.json'])
    with open(os.path.join(out_dir, 'target_files.sha256'), 'w', encoding='ascii', newline='\n') as f:
        for name in names:
            f.write('%s  %s\n' % (G.sha256_file(os.path.join(out_dir, name)), name))
    u, r, t = summ['universe'], summ['roles'], summ['training_sets']
    print('universe: %d records, %d users, %d locations, %d pairs' % (u['records'], u['users'], u['locations'], u['pairs']))
    print('regions: O %d, U %d, W_rule %.6f' % (n_O, n_U, n_U / n_locs))
    print('roles: %s' % {k: r[k] for k in ('bench_train', 'bench_valid', 'bench_test', 'extra')})
    print('bench_valid: drawn %d, returned %d, share %.6f, users %d' % (
        r['valid_drawn'], r['valid_returned_to_training'], r['valid_share_of_release_train'], r['users_with_valid_pair']))
    print('training sets: E1 %d pairs, E2 %d pairs; uncovered %s' % (
        t['E1_pairs'], t['E2_pairs'], [t[k] for k in sorted(t) if k.endswith('pair')]))
    print('W_q: %s' % {k: round(v, 6) for k, v in summ['queries']['W_q'].items()})
    print('wrote %d files to %s' % (len(names) + 1, out_dir))


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
