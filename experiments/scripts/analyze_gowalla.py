"""Prespecified analysis of the Gowalla measured-c experiment (MEASURED_C_GOWALLA_DESIGN.md,
Sections 3-5 and 7-9). Reads the scorer outputs and writes keyed records. numpy only.

Per user u with positives P_u and a candidate set S of n_S locations (score_gowalla.py stores
above and ties per positive):
  AUC_u(S) = 1 - sum_p (above + ties / 2) / (|P_u| n_S)             ties count one half
E2 estimands (C = O + U, W_u = n_U / n_C):
  E2_primary  every candidate
  E2_S1       candidates in the user's cells; a user without a local O or U candidate is dropped
  E2_S2       the degree bins holding both O and U candidates of the user: O restricted to them,
              U reweighted within them to O's bin distribution; target score
              (1 - W_u) AUC_u(O) + W_u AUC_u(U) with the original W_u; a user without such a
              bin is dropped
  E2_S3       candidates sharing a coordinate with a location the user has in R removed
Pairs (A, B), always A - B; d_O, d_U = per-user AUC differences, c_u = d_O - d_U:
  delta_O, delta_U, delta_target = mean(d_O - W_u c_u), exact
  c_bar = delta_O - delta_U;  c = mean(W_u c_u) / W = c_bar + Cov_u(W_u, c_u) / W;  W = mean(W_u)
  c_star = |delta_O| / W;  margin = c sign(delta_O) - c_star = -delta_target sign(delta_O) / W
  cov_W_c = Cov_u(W_u, c_u), the approximation error
K = 3 vs K = 2 is the primary pair (Section 6). Every interval is unadjusted (Section 7).
Recall@20, NDCG@20 and U intrusion are secondary and carry no identification claim.

Uncertainty (Section 8): 2,000 bootstrap replicates over users, each user carrying all of its
positives, with the trained seeds held fixed. One keyed weight matrix per clustering serves every
record, so all quantities of a replicate come from the same resample. A replicate's margin uses
that replicate's own sign of delta_O; delta_O_sign_flips is the share of replicates whose sign
differs from the point estimate. Sensitivity: clusters = home cells, for every record.
Seed 'mean' = the per-user values averaged over the seeds. Popularity has no seed: its one run
stands against every seed of the other model.

Completeness (Section 15): --tier fixes the runs that must exist (E2 seeds 0-4 in tier 1, 0-2 in
tier 2; E1 always 0-4). If one is missing, unfinished or inconsistent, nothing is written. The
candidate numbers of every user, on the full set and in S1, S2 (per bin) and S3, are derived here
from the target arrays and must equal the scorer's.

Runs dir: <E1|E2>/<model>_s<seed>/meta.json (training) and its score/{counts.npz,topk.npz,
meta.json}; popularity has only <E1|E2>/popularity_s0/score; optionally gate/K2 and gate/K3.
Writes records.tsv, categories.tsv, runs.tsv, analysis.json and analysis.log.

usage: python -I analyze_gowalla.py <runs dir> <target dir> <out dir> --tier 1|2 [--reps 2000]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gowalla_common as G  # noqa: E402

MODELS = ('popularity', 'mf', 'lgcn2', 'lgcn3')                    # ladder order (Section 6)
LAYERS = {'mf': 0, 'lgcn2': 2, 'lgcn3': 3}
PAIRS = (('lgcn3', 'lgcn2'), ('lgcn3', 'mf'), ('lgcn3', 'popularity'),
         ('lgcn2', 'mf'), ('lgcn2', 'popularity'), ('mf', 'popularity'))    # the first is the primary pair
E1_SEEDS = (0, 1, 2, 3, 4)
E2_SEEDS = {1: (0, 1, 2, 3, 4), 2: (0, 1, 2)}                      # by tier (Section 15)
ESTIMANDS = ('primary', 'S1', 'S2', 'S3')
COUNTS = {'primary': 'main', 'S1': 's1', 'S3': 's3'}
PUBLISHED = {'lgcn3': (0.1823, 0.1555), 'lgcn2': (0.1777, 0.1524)}  # Recall@20, NDCG@20 (Section 6)
CONFIG = {'lr': 0.001, 'regs': 1e-4, 'batch_size': 2048, 'embed_size': 64, 'max_epochs': 1000,
          'eval_every': 10, 'patience': 5, 'tie_counts_as_improvement': False}           # E1 and E2 (Section 6)
GATE_CONFIG = dict(CONFIG, eval_every=20, tie_counts_as_improvement=True)
COLUMNS = ('design', 'estimand', 'subject', 'seed', 'quantity', 'value', 'lo', 'hi', 'n_queries', 'cluster')


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ---------- inputs

class Target:
    """What every run must agree with, derived from the target arrays alone: the positives and, per
    user and region (O, U), the number of candidates in the full set, S1, S2 (per bin) and S3."""

    def __init__(self, target_dir):
        with open(os.path.join(target_dir, 'target_files.sha256'), encoding='ascii') as f:
            for line in f:
                sha, name = line.split()
                if G.sha256_file(os.path.join(target_dir, name)) != sha:
                    raise SystemExit('target: %s differs from target_files.sha256' % name)
        T = G.load_target(target_dir)
        self.Q, self.L, self.sha = T['n_queries'], T['n_locs'], T['files_sha256']
        self.home = T['query_home_cell'].astype(np.int64)
        self.is_U = T['loc_rel'] < 0
        region, loc, role = self.is_U.astype(np.int64), T['pair_loc'].astype(np.int64), T['pair_role']
        train = np.isin(role, (G.ROLE_TRAIN, G.ROLE_EXTRA))                  # the E2 training pairs
        bins = G.deg_bin(np.bincount(loc[train], minlength=self.L)).astype(np.int64)
        q = T['user_rel'][T['pair_user']].astype(np.int64)
        own = q >= 0                                                         # the queries' pairs in R
        q, loc, train, test = q[own], loc[own], train[own], role[own] == G.ROLE_TEST
        self.pos = np.sort(q[test] * self.L + loc[test])                     # (user, location) keys
        self.npos = np.bincount(q[test], minlength=self.Q)

        def around(rows, group):
            """Per user and region: the locations sharing a group with a pair in rows, and those of them in R."""
            k = int(group.max()) + 1
            keys = np.unique(q[rows] * k + group[loc[rows]])
            size = np.bincount(region * k + group, minlength=2 * k).reshape(2, k)
            inside = np.stack([np.bincount(keys // k, size[g][keys % k], self.Q) for g in (0, 1)], 1).astype(np.int64)
            mine = np.isin(q * k + group[loc], keys)
            return inside, np.bincount(q[mine] * 2 + region[loc[mine]], minlength=2 * self.Q).reshape(self.Q, 2)

        B = G.NBINS
        size = np.bincount(region * B + bins, minlength=2 * B).reshape(2, B)
        self.bins = size                                                     # locations per region and degree bin
        s2 = size - np.bincount((q * 2 + region[loc]) * B + bins[loc], minlength=self.Q * 2 * B).reshape(self.Q, 2, B)
        cell = np.where(T['loc_cell'] >= 0, T['loc_cell'], G.NCELL)          # an invalid coordinate is never local
        local, mine = around(train & (cell[loc] < G.NCELL), cell)
        same_place, _ = around(np.ones(len(q), dtype=bool), T['loc_coordid'].astype(np.int64))
        self.n = {'main': s2.sum(2), 's1': local - mine, 's2': s2, 's3': size.sum(1) - same_place}


def needed_runs(tier):
    learned = MODELS[1:]
    return ([('E1', 'popularity', 0)] + [('E1', m, s) for m in learned for s in E1_SEEDS]
            + [('E2', 'popularity', 0)] + [('E2', m, s) for m in learned for s in E2_SEEDS[tier]])


def run_dir(runs, kind, model, seed):
    return os.path.join(runs, kind, '%s_s%d' % (model, seed))


def load_run(runs, kind, model, seed, tg):
    """load_score of one run, after checking that it scored the selected checkpoint of a finished
    training under the design's configuration; also the two meta.json contents."""
    d = run_dir(runs, kind, model, seed)

    def need(cond, what):
        if not cond:
            raise SystemExit('%s %s seed %d: %s' % (kind, model, seed, what))

    sm = read_json(os.path.join(d, 'score', 'meta.json'))
    src, tm = sm['source'], None
    if model == 'popularity':
        need(src['model'] == 'popularity', 'not the popularity scorer')
    else:
        tm = read_json(os.path.join(d, 'meta.json'))
        need(src['model'] == 'run' and tm['kind'] == kind and src['K'] == tm['K'] == LAYERS[model]
             and src['seed'] == tm['seed'] == seed, 'kind, K or seed')
        need(tm['config'] == CONFIG, 'not the configuration of the design')
        need(tm['stopped'] in ('early_stopping', 'max_epochs'), 'training did not finish')
        need(tm['target_files_sha256'] == tg.sha, 'trained on another build of the target')
        need(src['best_sha256'] == tm['best_sha256'], 'the scored checkpoint is not the selected one')
        need(src['epoch'] == tm['best_epoch'], 'the scored checkpoint is not from the selected epoch')
    return load_score(os.path.join(d, 'score'), kind, tg), sm, tm


def load_score(d, kind, tg):
    """One scorer folder: the counts summed over each user's positives and the top-20 metrics, after
    every consistency check."""

    def need(cond, what):
        if not cond:
            raise SystemExit('%s: %s' % (d, what))

    sm = read_json(os.path.join(d, 'meta.json'))
    need(sm['kind'] == kind and sm['mode'] == 'full' and sm['passed'] is True, 'scorer kind, mode or checks')
    need(sm['target_files_sha256'] == tg.sha, 'scored on another build of the target')
    for name in ('counts.npz', 'topk.npz'):
        need(G.sha256_file(os.path.join(d, name)) == sm['files_sha256'][name], name + ' differs from its recorded sha256')

    with np.load(os.path.join(d, 'counts.npz'), allow_pickle=False) as z:
        c = {k: z[k] for k in z.files}
    q = c['q'].astype(np.int64)
    start = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    need(np.array_equal(q[start], np.arange(tg.Q)), 'rows are not grouped by user')
    need(np.array_equal(np.sort(q * tg.L + c['loc']), tg.pos), 'positives differ from the release test pairs')
    u = {'npos': tg.npos}
    sets = ('main', 's1', 's3', 's2') if kind == 'E2' else ('main',)
    for name in sets:
        n = c[name + '_n'].astype(np.int64)
        need(np.array_equal(n, np.repeat(n[start], tg.npos, axis=0)), name + '_n varies within a user')
        u[name + '_n'] = n[start]
        need(np.array_equal(n[start], tg.n[name] if kind == 'E2' else tg.n[name] * [1, 0]),
             name + ': candidate numbers differ from those derived from the target')
        for x in ('_above', '_ties'):
            u[name + x] = np.add.reduceat(c[name + x].astype(np.int64), start, axis=0)
        need((u[name + '_above'] + u[name + '_ties'] <= u[name + '_n'] * tg.npos.reshape((-1,) + (1,) * (n.ndim - 1))).all(),
             name + ': more candidates above or tied than exist')
    if kind == 'E2':
        for x in ('_above', '_ties'):
            need(np.array_equal(u['s2' + x].sum(2), u['main' + x]), 'degree bins do not add up')
            need((u['s1' + x] <= u['main' + x]).all() and (u['s3' + x] <= u['main' + x]).all(), 'S1 or S3 exceeds the full set')

    with np.load(os.path.join(d, 'topk.npz'), allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    need(np.array_equal(t['q'], np.arange(tg.Q)), 'top-20 rows')
    qk = np.arange(tg.Q, dtype=np.int64)[:, None] * tg.L
    for r in 'OC':
        hits = np.isin(qk + t['top%s_loc' % r], tg.pos).sum(1)
        need(np.abs(hits / tg.npos - t['recall_' + r]).max() < 1e-12, 'Recall@20 over %s differs from its list' % r)
        u['hits_' + r], u['recall_' + r], u['ndcg_' + r] = hits, t['recall_' + r], t['ndcg_' + r]
    need((u['hits_C'] <= u['hits_O']).all() and (u['ndcg_C'] <= u['ndcg_O']).all(), 'a metric over C exceeds its value over O')
    u['u_in_top20'] = tg.is_U[t['topC_loc']].sum(1)
    need(np.array_equal(u['u_in_top20'], t['u_in_topC']), 'U intrusion differs from its list')
    return u


# ---------- per-user values

def auc(n, above, ties, npos):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 1.0 - (above + 0.5 * ties) / (npos * n)


def user_values(u, est):
    """Per-user W and AUC over O, U and C of one E2 run; nan for a user the estimand drops."""
    npos = u['npos']
    if est == 'S2':
        n, a, t = u['s2_n'], u['s2_above'], u['s2_ties']               # users x (O, U) x 8 degree bins
        common = (n > 0).all(1)                                         # bins holding both O and U candidates
        nO = np.where(common, n[:, 0], 0)
        kept = nO.sum(1)
        W = u['main_n'][:, 1] / u['main_n'].sum(1)
        aO = auc(kept, np.where(common, a[:, 0], 0).sum(1), np.where(common, t[:, 0], 0).sum(1), npos)
        aU_bin = auc(n[:, 1], a[:, 1], t[:, 1], npos[:, None])
        with np.errstate(divide='ignore', invalid='ignore'):
            aU = np.where(common, nO * aU_bin, 0.0).sum(1) / kept
        v = {'W': W, 'auc_O': aO, 'auc_U': aU, 'auc_C': (1 - W) * aO + W * aU, 'O_share_kept': kept / n[:, 0].sum(1)}
        drop = kept == 0
    else:
        n, a, t = (u[COUNTS[est] + x] for x in ('_n', '_above', '_ties'))
        drop = (n == 0).any(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            W = n[:, 1] / n.sum(1)
        v = {'W': W, 'auc_O': auc(n[:, 0], a[:, 0], t[:, 0], npos), 'auc_U': auc(n[:, 1], a[:, 1], t[:, 1], npos),
             'auc_C': auc(n.sum(1), a.sum(1), t.sum(1), npos), 'n_O': n[:, 0].astype(float), 'n_U': n[:, 1].astype(float)}
        gap = np.abs((1 - W) * v['auc_O'] + W * v['auc_U'] - v['auc_C'])[~drop]
        if gap.max() > 1e-12:
            raise SystemExit('%s: AUC(C) differs from (1 - W) AUC(O) + W AUC(U) by %g' % (est, gap.max()))
    if est == 'primary':
        if drop.any():
            raise SystemExit('a user without O or U candidates')
        for k in ('recall_O', 'recall_C', 'ndcg_O', 'ndcg_C'):
            v[k] = u[k]
        v.update(hits_O=u['hits_O'].astype(float), hits_C=u['hits_C'].astype(float),
                 u_in_top20=u['u_in_top20'].astype(float), any_u_in_top20=(u['u_in_top20'] > 0).astype(float))
    for x in v.values():
        x[drop] = np.nan
    return v


def o_values(u):
    """The benchmark's own metrics of one run, over O."""
    n, a, t = u['main_n'][:, 0], u['main_above'][:, 0], u['main_ties'][:, 0]
    return {'auc_O': auc(n, a, t, u['npos']), 'recall_O': u['recall_O'], 'ndcg_O': u['ndcg_O']}


def mean_of(vs):
    return {k: np.mean([v[k] for v in vs], axis=0) for k in vs[0]}


# ---------- bootstrap

class Boot:
    """Cluster bootstrap over users: one keyed multinomial weight matrix (replicates x clusters)."""

    def __init__(self, labels, reps, key):
        uniq, self.inv = np.unique(labels, return_inverse=True)
        self.k = len(uniq)
        r = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
        p = np.full(self.k, 1.0 / self.k)
        self.K = np.empty((reps, self.k), dtype=np.uint8)
        for a in range(0, reps, 100):
            w = r.multinomial(self.k, p, size=min(100, reps - a))
            if w.max() > 255:
                raise SystemExit('bootstrap weight above 255')
            self.K[a:a + len(w)] = w

    def means(self, V):
        """V (users x m); nan rows are dropped users. Point means, replicate means, users kept."""
        bad = np.isnan(V)
        if (bad != bad[:, :1]).any():
            raise ValueError('the columns drop different users')
        ok = ~bad[:, 0]
        S = np.zeros((self.k, V.shape[1]))
        np.add.at(S, self.inv[ok], V[ok])
        size = np.bincount(self.inv[ok], minlength=self.k).astype(float)
        reps = np.empty((len(self.K), V.shape[1]))
        for a in range(0, len(self.K), 200):
            w = self.K[a:a + 200].astype(np.float64)
            reps[a:a + 200] = (w @ S) / (w @ size)[:, None]
        return V[ok].mean(0), reps, int(ok.sum())

    def stats(self, cols, derive):
        """{quantity: (value, lo, hi)}, the replicates and the users kept; derive maps means to quantities."""
        names = list(cols)
        pt, rp, n = self.means(np.stack([cols[k] for k in names], 1))
        P = derive({k: pt[i] for i, k in enumerate(names)})
        R = derive({k: rp[:, i] for i, k in enumerate(names)})
        st = {k: (float(P[k]), float(np.percentile(R[k], 2.5)), float(np.percentile(R[k], 97.5))) for k in P}
        return st, R, n


# ---------- quantities

def same(m):
    return m


def model_cols(v, est):
    c = {k: v[k] for k in ('auc_O', 'auc_U', 'auc_C')}
    c['auc_U_minus_O'] = v['auc_U'] - v['auc_O']
    c['auc_C_minus_O'] = v['auc_C'] - v['auc_O']
    if est == 'primary':
        for m in ('recall', 'ndcg'):
            c[m + '_O'], c[m + '_C'] = v[m + '_O'], v[m + '_C']
            c[m + '_C_minus_O'] = v[m + '_C'] - v[m + '_O']
        for k in ('u_in_top20', 'any_u_in_top20', 'hits_O', 'hits_C'):
            c[k] = v[k]
    return c


def model_derive(m):
    out = {k: x for k, x in m.items() if k not in ('hits_O', 'hits_C')}
    if 'hits_O' in m:              # of the (user, positive) pairs in the top 20 over O, the share that leaves it over C
        out['top20_dropped'] = (m['hits_O'] - m['hits_C']) / m['hits_O']
    return out


def pair_cols(va, vb, est):
    dO, dU, W = va['auc_O'] - vb['auc_O'], va['auc_U'] - vb['auc_U'], va['W']
    Wc = W * (dO - dU)
    c = {'delta_O': dO, 'delta_U': dU, 'delta_target': dO - Wc, 'W': W, 'Wc': Wc}
    if est == 'primary':
        for m in ('recall', 'ndcg'):
            for r in 'OC':
                c['delta_%s_%s' % (m, r)] = va['%s_%s' % (m, r)] - vb['%s_%s' % (m, r)]
        for k in ('u_in_top20', 'any_u_in_top20'):
            c['delta_' + k] = va[k] - vb[k]
        for side, v in (('A', va), ('B', vb)):
            c['hits_O_' + side], c['hits_C_' + side] = v['hits_O'], v['hits_C']
    return c


def pair_derive(m):
    dO, W = m['delta_O'], m['W']
    out = {k: x for k, x in m.items() if k not in ('W', 'Wc') and not k.startswith('hits_')}
    out['delta_U_minus_O'] = m['delta_U'] - dO
    out['c_bar'] = dO - m['delta_U']
    out['c'] = m['Wc'] / W
    out['c_star'] = np.abs(dO) / W
    out['margin'] = out['c'] * np.sign(dO) - out['c_star']
    out['cov_W_c'] = m['Wc'] - W * out['c_bar']
    for k in ('recall', 'ndcg'):
        if 'delta_%s_O' % k in m:
            out['delta_%s_C_minus_O' % k] = m['delta_%s_C' % k] - m['delta_%s_O' % k]
    if 'hits_O_A' in m:
        left = {x: (m['hits_O_' + x] - m['hits_C_' + x]) / m['hits_O_' + x] for x in 'AB'}
        out['delta_top20_dropped'] = left['A'] - left['B']
    return out


def category(o, c):
    """Section 7's language for one pair: o and c are (value, lo, hi) of its difference over O and on C."""
    so, sc = (int(x[1] > 0) - int(x[2] < 0) for x in (o, c))
    if so and sc:
        return 'reversal' if so != sc else 'resolved_same_sign'
    if sc:
        return 'newly_resolved'
    return 'no_longer_resolved' if so else 'unresolved_in_both'


# ---------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('runs')
    ap.add_argument('target')
    ap.add_argument('out')
    ap.add_argument('--tier', type=int, required=True, choices=[1, 2])
    ap.add_argument('--reps', type=int, default=2000)
    a = ap.parse_args(argv)
    records, cats, table, log, shas, versions = [], [], [], [], {}, {}

    def say(line):
        print(line, flush=True)
        log.append(line)

    def rec(estimand, subject, seed, quantity, st, n, cluster='user'):
        records.append(('gowalla', estimand, subject, str(seed), quantity) + tuple(st) + (n, cluster))

    # ---------- load: every run of the tier, or nothing
    runs = needed_runs(a.tier)
    missing = ['%s/%s_s%d' % r for r in runs
               if not os.path.exists(os.path.join(run_dir(a.runs, *r), 'score', 'meta.json'))]
    if missing:
        raise SystemExit('tier %d is incomplete, nothing written; missing: %s' % (a.tier, ', '.join(missing)))
    names = ['%s/%s_s%d' % r for r in runs]
    unused = sorted('%s/%s' % (k, x) for k in ('E1', 'E2') for x in os.listdir(os.path.join(a.runs, k))
                    if '%s/%s' % (k, x) not in names)
    if unused:
        say('present but outside tier %d, not read: %s' % (a.tier, ', '.join(unused)))
    tg = Target(a.target)
    e1, e2 = {}, {}                                                   # e1[(m, s)]; e2[(est, m, s)]
    for kind, m, s in runs:
        u, sm, tm = load_run(a.runs, kind, m, s, tg)
        if kind == 'E2':
            for est in ESTIMANDS:
                e2[(est, m, s)] = user_values(u, est)
        else:
            e1[(m, s)] = o_values(u)
        shas['%s/%s_s%d' % (kind, m, s)] = sm['files_sha256']
        for what, meta in (('score', sm), ('train', tm)):
            if meta:
                versions.setdefault(what, {}).setdefault(json.dumps(meta['code_sha256'], sort_keys=True), []).append(
                    '%s/%s_s%d' % (kind, m, s))
        tm = tm or {}
        table.append([kind, m, s, tm.get('stopped', ''), tm.get('epochs_run', ''), tm.get('best_epoch', ''),
                      tm.get('best_valid_recall20', ''), tm.get('train_seconds', ''), sm['seconds'],
                      tm.get('device', sm['device']), tm.get('best_sha256', '')])
    say('tier %d: %d runs loaded; %d users, %d positives; every run agrees with target %s' % (
        a.tier, len(runs), tg.Q, len(tg.pos), tg.sha[:12]))
    say('checks passed for every run: configuration, checkpoint, positives, candidate numbers of every user (full set, '
        'S1, S2 per bin, S3), lists against Recall@20, no metric over C above its value over O, '
        'AUC(C) = (1 - W) AUC(O) + W AUC(U) for every user')
    for what in sorted(versions):
        say('%s code versions: %d%s' % (what, len(versions[what]), '' if len(versions[what]) == 1 else '  <-- more than one'))

    seeds = E2_SEEDS[a.tier]
    for m in MODELS:
        own = (0,) if m == 'popularity' else None
        for est in ESTIMANDS:
            e2[(est, m, 'mean')] = mean_of([e2[(est, m, s)] for s in own or seeds])
        e1[(m, 'mean')] = mean_of([e1[(m, s)] for s in own or E1_SEEDS])

    def pick(table_, m, s, *est):
        return table_[est + (m, 0 if m == 'popularity' and s != 'mean' else s)]

    def own_seeds(m, all_seeds):
        return ((0,) if m == 'popularity' else tuple(all_seeds)) + ('mean',)

    boots = {'user': Boot(np.arange(tg.Q), a.reps, 'gowalla|user'), 'home_cell': Boot(tg.home, a.reps, 'gowalla|home_cell')}
    say('bootstrap: %d replicates; %d users; %d home cells' % (a.reps, boots['user'].k, boots['home_cell'].k))

    # ---------- E2: coverage, models and pairs, for every estimand
    for est in ESTIMANDS:
        name = 'E2_' + est
        any_run = e2[(est, 'popularity', 0)]                          # candidate sets are the same in every run
        st, _, n = boots['user'].stats({k: any_run[k] for k in ('W', 'n_O', 'n_U', 'O_share_kept') if k in any_run}, same)
        for k in st:
            rec(name, 'coverage', 'all', k, st[k], n)
        rec(name, 'coverage', 'all', 'users_dropped', (tg.Q - n, np.nan, np.nan), tg.Q)
        for cluster, boot in boots.items():
            for m in MODELS:
                for s in own_seeds(m, seeds):
                    st, _, n = boot.stats(model_cols(e2[(est, m, s)], est), model_derive)
                    for k in st:
                        rec(name, m, s, k, st[k], n, cluster)
            for A, B in PAIRS:
                for s in tuple(seeds) + ('mean',):
                    st, R, n = boot.stats(pair_cols(pick(e2, A, s, est), pick(e2, B, s, est), est), pair_derive)
                    for k in st:
                        rec(name, '%s-%s' % (A, B), s, k, st[k], n, cluster)
                    dO, dT, margin = st['delta_O'][0], st['delta_target'][0], st['margin'][0]
                    rec(name, '%s-%s' % (A, B), s, 'delta_O_sign_flips',
                        (float(np.mean(np.sign(R['delta_O']) != np.sign(dO))), np.nan, np.nan), n, cluster)
                    if abs(dT) > 1e-12 and (margin > 0) != (dO * dT < 0):
                        raise SystemExit('%s %s-%s seed %s: the margin and the signs disagree' % (name, A, B, s))
                    cats.append((name, 'auc', '%s-%s' % (A, B), s, cluster, category(st['delta_O'], st['delta_target'])))
                    if est == 'primary':
                        for k in ('recall', 'ndcg'):
                            cats.append((name, k, '%s-%s' % (A, B), s, cluster,
                                         category(st['delta_%s_O' % k], st['delta_%s_C' % k])))

    # ---------- E1: the benchmark's own metrics and pairs, over O
    for cluster, boot in boots.items():
        for m in MODELS:
            for s in own_seeds(m, E1_SEEDS):
                st, _, n = boot.stats(e1[(m, s)], same)
                for k in st:
                    rec('E1_benchmark', m, s, k, st[k], n, cluster)
        for A, B in PAIRS:
            for s in E1_SEEDS + ('mean',):
                va, vb = pick(e1, A, s), pick(e1, B, s)
                st, _, n = boot.stats({k: va[k] - vb[k] for k in va}, same)
                for k, q in (('auc_O', 'delta_O'), ('recall_O', 'delta_recall_O'), ('ndcg_O', 'delta_ndcg_O')):
                    rec('E1_benchmark', '%s-%s' % (A, B), s, q, st[k], n, cluster)

    # ---------- training side: E2-O minus E1-O, same users, positives and filter on O (Section 3)
    for m in MODELS:
        own = (0,) if m == 'popularity' else seeds
        d = {s: {k: e2[('primary', m, s)][k] - e1[(m, s)][k] for k in ('auc_O', 'recall_O', 'ndcg_O')} for s in own}
        d['mean'] = mean_of([d[s] for s in own])
        for cluster, boot in boots.items():
            for s in own + ('mean',):
                st, _, n = boot.stats(d[s], same)
                for k in st:
                    rec('training_side', m, s, k, st[k], n, cluster)

    # ---------- reproduction gate (Section 6); its runs enter no estimand
    for m in ('lgcn3', 'lgcn2'):
        p = os.path.join(a.runs, 'gate', 'K%d' % LAYERS[m], 'meta.json')
        if os.path.exists(p):
            g = read_json(p)
            if [g[k] for k in ('kind', 'K', 'seed', 'config', 'target_files_sha256')] != ['gate', LAYERS[m], 0, GATE_CONFIG, tg.sha]:
                raise SystemExit('gate %s: kind, K, seed, configuration or target' % m)
            for k, v in (('recall_test', g['gate_best_recall20']), ('ndcg_test', g['gate_ndcg20_at_best']),
                         ('recall_minus_published', g['gate_best_recall20'] - PUBLISHED[m][0]),
                         ('ndcg_minus_published', g['gate_ndcg20_at_best'] - PUBLISHED[m][1]),
                         ('best_epoch', g['gate_best_epoch'])):
                rec('gate', m, 0, k, (v, np.nan, np.nan), tg.Q)
        else:
            say('gate: no meta.json for %s' % m)

    # ---------- write
    os.makedirs(a.out, exist_ok=True)

    def write(name, head, rows):
        with open(os.path.join(a.out, name), 'w', encoding='utf-8', newline='\n') as f:
            f.write('\t'.join(head) + '\n')
            for r in rows:
                f.write('\t'.join('%.10g' % x if isinstance(x, float) else str(x) for x in r) + '\n')

    write('records.tsv', COLUMNS, records)
    write('categories.tsv', ('estimand', 'metric', 'pair', 'seed', 'cluster', 'category'), cats)
    write('runs.tsv', ('kind', 'model', 'seed', 'stopped', 'epochs_run', 'best_epoch', 'best_valid_recall20',
                       'train_seconds', 'score_seconds', 'device', 'best_sha256'), table)
    G.write_json(os.path.join(a.out, 'analysis.json'), {
        'design': 'MEASURED_C_GOWALLA_DESIGN.md, fixed 2026-12-08', 'tier': a.tier, 'reps': a.reps,
        'target_files_sha256': tg.sha, 'numpy': np.__version__, 'inputs_sha256': shas,
        'code_sha256': G.sha256_files([os.path.abspath(__file__), G.__file__]),
        'run_code_versions': {w: [{'code_sha256': json.loads(k), 'runs': v} for k, v in versions[w].items()] for w in versions}})
    say('wrote %d records and %d categories to %s' % (len(records), len(cats), os.path.basename(os.path.normpath(a.out))))
    with open(os.path.join(a.out, 'analysis.log'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
