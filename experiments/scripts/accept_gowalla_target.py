"""Acceptance checks 1-8 of the Gowalla target (design Section 2).

Checks 1-3, 5 and 7 are recomputed from the raw inputs with Python sets and dicts, a code
path independent of build_gowalla_target.py (which sorts numpy arrays). Check 8 compares
target_files.sha256 with a reference copy (--reference), for the byte-identical rebuild on
HPC. Writes <target dir>/acceptance.json and exits 1 if any check fails.

usage: python -I accept_gowalla_target.py <snap gz> <release dir> <target dir>
                 [--card <tool/library/cards/gowalla.json>] [--reference <target_files.sha256>]
"""
import argparse
import collections
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gowalla_common as G  # noqa: E402

SHIFT = 32


def read_mapping(path):
    with open(path, encoding='utf-8') as f:
        assert f.readline().split() == ['org_id', 'remap_id']
        return {int(b): int(a) for a, b in (line.split() for line in f if line.strip())}


def read_split(path, umap, imap):
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            p = line.split()
            if p:
                u = umap[int(p[0])]
                out.extend((u << SHIFT) | imap[int(x)] for x in p[1:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('snap')
    ap.add_argument('release')
    ap.add_argument('target')
    ap.add_argument('--card')
    ap.add_argument('--reference')
    a = ap.parse_args()
    E = G.EXPECT
    T = G.load_target(a.target)
    res = collections.OrderedDict()

    def check(name, ok, **detail):
        res[name] = dict(passed=bool(ok), **detail)
        print('%-34s %s  %s' % (name, 'PASS' if ok else 'FAIL', json.dumps(detail, sort_keys=True)[:300]))

    # 1. snapshot; 2. universe -- an independent pass over the raw file (a second pass, for
    # check 7, comes after these sets are freed, to keep the peak memory low)
    sha, nbytes = G.sha256_file(a.snap), os.path.getsize(a.snap)
    pairs, users, locs = set(), set(), set()
    records = 0
    with gzip.open(a.snap, 'rt', encoding='utf-8') as f:
        for line in f:
            p = line.split()
            u, lo = int(p[0]), int(p[4])
            pairs.add((u << SHIFT) | lo)
            users.add(u)
            locs.add(lo)
            records += 1
    check('1 snapshot', sha == G.SNAP_SHA256 and nbytes == G.SNAP_BYTES and records == E['records'],
          sha256=sha, bytes=nbytes, records=records)
    stored = np.sort((T['user_snap'][T['pair_user']].astype(np.int64) << SHIFT) | T['loc_snap'][T['pair_loc']])
    raw = np.sort(np.fromiter(pairs, dtype=np.int64, count=len(pairs)))
    check('2 universe', (len(users), len(locs), len(pairs)) == (E['users'], E['locations'], E['pairs'])
          and np.array_equal(raw, stored)
          and np.array_equal(T['user_snap'], np.sort(np.fromiter(users, np.int64)))
          and np.array_equal(T['loc_snap'], np.sort(np.fromiter(locs, np.int64))),
          users=len(users), locations=len(locs), pairs=len(pairs), stored_pairs_equal=bool(np.array_equal(raw, stored)))

    # 3. release identity and positives
    rel = a.release
    shas = {k: G.sha256_file(os.path.join(rel, k)) for k in G.RELEASE_SHA256}
    umap = read_mapping(os.path.join(rel, 'user_list.txt'))      # release id -> SNAP id
    imap = read_mapping(os.path.join(rel, 'item_list.txt'))
    train = read_split(os.path.join(rel, 'train.txt'), umap, imap)
    test = read_split(os.path.join(rel, 'test.txt'), umap, imap)
    ru, ri = set(umap.values()), set(imap.values())
    rset = set(train) | set(test)
    induced = {k for k in pairs if (k >> SHIFT) in ru and (k & 0xFFFFFFFF) in ri}
    qt_ok = len(T['query_target']) == len(umap) and all(
        int(T['user_snap'][T['query_target'][q]]) == s for q, s in umap.items())
    lr = T['loc_rel']
    item_loc = np.full(len(imap), -1, dtype=np.int64)
    item_loc[lr[lr >= 0]] = np.flatnonzero(lr >= 0)
    it_ok = bool(int((lr >= 0).sum()) == len(imap) and (item_loc >= 0).all() and np.array_equal(
        T['loc_snap'][item_loc], np.array([imap[i] for i in range(len(imap))], dtype=np.int64)))
    check('3 release identity and positives',
          shas == G.RELEASE_SHA256 and len(ru) == len(umap) == E['rel_users'] and len(ri) == len(imap) == E['rel_items']
          and ru <= users and ri <= locs and len(train) == E['rel_train'] and len(test) == E['rel_test']
          and len(set(train)) == len(train) and len(set(test)) == len(test) and not (set(train) & set(test))
          and rset <= pairs and induced == rset and len(induced) == E['rel_pairs'] and qt_ok and it_ok,
          users=len(umap), items=len(imap), train=len(train), test=len(test),
          release_pairs_not_in_R=len(rset - pairs), R_on_rectangle=len(induced),
          rectangle_equals_release=induced == rset, stored_identity=bool(qt_ok and it_ok))

    # 4. regions
    nO, nU = int((lr >= 0).sum()), int((lr < 0).sum())
    check('4 regions', nO == E['rel_items'] and nU == E['U_locations'] and round(nU / (nO + nU), 6) == E['W_rule'],
          O=nO, U=nU, W_rule=nU / (nO + nU))

    # 5. W_q of the queries, from the raw pair set
    R_u, RU_u = collections.Counter(), collections.Counter()
    for k in pairs:
        u = k >> SHIFT
        if u in ru:
            R_u[u] += 1
            if (k & 0xFFFFFFFF) not in ri:
                RU_u[u] += 1
    L, nU_raw = len(locs), len(locs - ri)
    W = np.array([(nU_raw - RU_u[s]) / (L - R_u[s]) for s in umap.values()])
    got = {'mean': round(float(W.mean()), 6), 'min': round(float(W.min()), 6),
           'median': round(float(np.median(W)), 6), 'max': round(float(W.max()), 6)}
    want = {'mean': E['W_mean'], 'min': E['W_min'], 'median': E['W_median'], 'max': E['W_max']}
    card_ok = None
    if a.card:
        with open(a.card, encoding='utf-8') as f:
            pq = json.load(f)['exclusion']['per_query']
        card = {'mean': pq['W_bar'], 'min': pq['W_q']['min'], 'median': pq['W_q']['median'], 'max': pq['W_q']['max']}
        card_ok = card == got
    check('5 W_q matches the card', got == want and card_ok is not False and len(W) == E['rel_users'],
          W_q=got, card_compared=card_ok is not None)

    # 6. pair roles
    role = T['pair_role']
    keys = (T['user_snap'][T['pair_user']].astype(np.int64) << SHIFT) | T['loc_snap'][T['pair_loc']]
    cnt = {G.ROLE_NAMES[r]: int((role == r).sum()) for r in G.ROLE_NAMES}
    test_ok = set(keys[role == G.ROLE_TEST].tolist()) == set(test)
    train_ok = set(keys[(role == G.ROLE_TRAIN) | (role == G.ROLE_VALID)].tolist()) == set(train)
    extra_ok = cnt['extra'] == E['pairs'] - E['rel_pairs']
    pu, pl = T['pair_user'], T['pair_loc']
    tr1 = role == G.ROLE_TRAIN
    tr2 = tr1 | (role == G.ROLE_EXTRA)
    rel_u_cov = np.bincount(pu[tr1], minlength=T['n_users'])[T['query_target']].min() > 0
    rel_l_cov = np.bincount(pl[tr1], minlength=T['n_locs'])[lr >= 0].min() > 0
    tgt_u_cov = np.bincount(pu[tr2], minlength=T['n_users']).min() > 0
    tgt_l_cov = np.bincount(pl[tr2], minlength=T['n_locs']).min() > 0
    n_valid = cnt['bench_valid']
    summ_roles = T['summary']['roles']
    valid_users = len(np.unique(pu[role == G.ROLE_VALID]))
    check('6 pair roles', set(np.unique(role).tolist()) <= set(G.ROLE_NAMES) and sum(cnt.values()) == len(role)
          and test_ok and train_ok and extra_ok and rel_u_cov and rel_l_cov and tgt_u_cov and tgt_l_cov
          and summ_roles['valid_drawn'] == int(round(G.VALID_FRACTION * E['rel_train']))
          and summ_roles['valid_drawn'] - summ_roles['valid_returned_to_training'] == n_valid,
          counts=cnt, valid_share_of_release_train=n_valid / E['rel_train'], users_with_valid_pair=valid_users,
          valid_returned_to_training=summ_roles['valid_returned_to_training'],
          coverage={'release_users': bool(rel_u_cov), 'release_locations': bool(rel_l_cov),
                    'target_users': bool(tgt_u_cov), 'target_locations': bool(tgt_l_cov)})

    # 7. coordinates: most frequent (lat, lon), ties to the smallest pair
    del pairs, users, locs, raw, stored, rset, induced, train, test, keys, R_u, RU_u
    coords = collections.defaultdict(int)
    with gzip.open(a.snap, 'rt', encoding='utf-8') as f:
        for line in f:
            p = line.split()
            coords[(int(p[4]), float(p[2]), float(p[3]))] += 1
    best, ncoord = {}, collections.Counter()
    for (lo, la, ln), c in coords.items():
        ncoord[lo] += 1
        b = best.get(lo)
        if b is None or c > b[0] or (c == b[0] and (la, ln) < (b[1], b[2])):
            best[lo] = (c, la, ln)
    del coords
    lat = np.array([best[s][1] for s in T['loc_snap'].tolist()])
    lon = np.array([best[s][2] for s in T['loc_snap'].tolist()])
    nco = np.array([ncoord[s] for s in T['loc_snap'].tolist()])
    valid = G.coord_valid(lat, lon)
    cid = {}
    same_cid = True
    for i, (x, y) in enumerate(zip(lat.tolist(), lon.tolist())):
        c = int(T['loc_coordid'][i])
        if cid.setdefault((x, y), c) != c:
            same_cid = False
    same_cid = same_cid and len(cid) == len(np.unique(T['loc_coordid']))
    check('7 coordinates', np.array_equal(lat, T['loc_lat']) and np.array_equal(lon, T['loc_lon'])
          and np.array_equal(nco, T['loc_ncoord']) and np.array_equal(valid, T['loc_valid'])
          and np.array_equal(G.cell_of(lat, lon, valid), T['loc_cell']) and same_cid,
          locations_with_more_than_one_coordinate=int((nco > 1).sum()),
          locations_with_invalid_coordinate=int((~valid).sum()), coordinate_ids_consistent=same_cid)

    # 8. byte-identical rebuild
    if a.reference:
        with open(a.reference, encoding='ascii') as f:
            ref = f.read()
        with open(os.path.join(a.target, 'target_files.sha256'), encoding='ascii') as f:
            here = f.read()
        check('8 byte-identical rebuild', ref == here, files=len(here.splitlines()))
    else:
        res['8 byte-identical rebuild'] = {'passed': None, 'note': 'run on HPC with --reference'}

    out = {'design': 'MEASURED_C_GOWALLA_DESIGN.md Section 2, fixed 2026-12-08',
           'target_files_sha256': T['files_sha256'], 'checks': res,
           'all_passed': all(v['passed'] is not False for v in res.values())}
    G.write_json(os.path.join(a.target, 'acceptance.json'), out)
    print('ALL PASSED' if out['all_passed'] else 'FAILED')
    sys.exit(0 if out['all_passed'] else 1)


if __name__ == '__main__':
    main()
