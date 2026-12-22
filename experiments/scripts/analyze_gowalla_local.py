"""Post hoc analysis of the Gowalla experiment: the nearby candidates, matched on training degree.

Definitions and reading rule: GOWALLA_POSTHOC_20261211.md, written on 2026-12-11 after the main results
and before any matched value existed. Input: the class counts of count_gowalla_local.py for the 16 E2
runs. Two estimands, both on the candidates of S1:
  E2_S1S2     the rule of S2 (design Section 5) with its 8 bins: for each user the bins that hold both
              O and U candidates; O restricted to them, U reweighted within them to O's distribution;
              target score (1 - W_u) AUC_u(O) + W_u AUC_u(U) with the W_u of S1
  E2_S1exact  the same rule with one class per training degree (1..99, and 100 or more), so that
              popularity, which scores by the degree, has the same AUC on O and on U for every user
A user without a common bin is dropped; their number is recorded. Quantities, bootstrap (the same keyed
resamples) and categories are those of analyze_gowalla.py, which is imported unchanged.

Checks: every run is complete and belongs to the main analysis (checkpoint, target); the candidate
numbers per user, region and class are derived here from the target arrays and equal those of every run;
S1 recomputed from the class counts gives the categories of the main analysis and its values and
intervals to 1e-6; popularity's two AUCs agree for every user at equal degree. If one fails, nothing is
written.

usage: python -I analyze_gowalla_local.py COUNTS_DIR TARGET_DIR MAIN_ANALYSIS_DIR OUT_DIR [--reps 2000]
Writes records.tsv, categories.tsv, summary.md, analysis.json and analysis.log.
"""
import argparse
import csv
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_gowalla as A  # noqa: E402
import count_gowalla_local as C  # noqa: E402
import gowalla_common as G  # noqa: E402

SEEDS = A.E2_SEEDS[1]
MATCHED = ('S1S2', 'S1exact')
TOLERANCE = 1e-6


def class_numbers(T):
    """Nearby candidates per user, region and degree class, from the target arrays alone."""
    NC, Q = C.NC, T['n_queries']
    loc, role = T['pair_loc'].astype(np.int64), T['pair_role']
    train = np.isin(role, (G.ROLE_TRAIN, G.ROLE_EXTRA))
    deg = np.bincount(loc[train], minlength=T['n_locs'])
    seg = (T['loc_rel'] < 0) * NC + np.minimum(deg, NC) - 1
    cell = T['loc_cell'].astype(np.int64)
    q = T['user_rel'][T['pair_user']].astype(np.int64)
    own = (q >= 0) & (cell[loc] >= 0)                                    # the queries' pairs at a valid coordinate
    q, loc, train = q[own], loc[own], train[own]
    near = np.unique(q[train] * G.NCELL + cell[loc[train]])              # (user, cell) with a training pair
    cells, row = np.unique(near % G.NCELL, return_inverse=True)
    at = np.full(G.NCELL, -1)
    at[cells] = np.arange(len(cells))
    inside = np.flatnonzero((cell >= 0) & (at[np.maximum(cell, 0)] >= 0))
    size = np.bincount(at[cell[inside]] * 2 * NC + seg[inside], minlength=len(cells) * 2 * NC).reshape(-1, 2 * NC)
    n = np.zeros((Q, 2 * NC), dtype=np.int64)
    for k in range(0, len(near), 20000):
        np.add.at(n, near[k:k + 20000] // G.NCELL, size[row[k:k + 20000]])
    mine = np.isin(q * G.NCELL + cell[loc], near)
    n -= np.bincount(q[mine] * 2 * NC + seg[loc[mine]], minlength=Q * 2 * NC).reshape(Q, 2 * NC)
    return n.reshape(Q, 2, NC)


def in_bins(x):
    """Class counts summed within the 8 bins of S2."""
    lower = np.array([lo for lo, _ in G.DEG_BINS])
    b = np.searchsorted(lower, np.arange(1, C.NC + 1), side='right') - 1
    return np.stack([x[..., b == k].sum(-1) for k in range(len(lower))], -1)


def s1(n, a, t, npos):
    """Per-user W and AUC over O and U of S1; nan for a user without a candidate in one of them."""
    n, a, t = n.sum(2), a.sum(2), t.sum(2)
    with np.errstate(divide='ignore', invalid='ignore'):
        W = n[:, 1] / n.sum(1)
    v = {'W': W, 'auc_O': A.auc(n[:, 0], a[:, 0], t[:, 0], npos), 'auc_U': A.auc(n[:, 1], a[:, 1], t[:, 1], npos)}
    v['auc_C'] = A.auc(n.sum(1), a.sum(1), t.sum(1), npos)
    for x in v.values():
        x[(n == 0).any(1)] = np.nan
    return v


def matched(n, a, t, npos, W):
    """The same at matched degree: n, a, t are users x (O, U) x bins and W is the W_u of S1."""
    common = (n > 0).all(1)
    nO = np.where(common, n[:, 0], 0)
    kept = nO.sum(1)
    aO = A.auc(kept, np.where(common, a[:, 0], 0).sum(1), np.where(common, t[:, 0], 0).sum(1), npos)
    aU_bin = A.auc(n[:, 1], a[:, 1], t[:, 1], npos[:, None])
    with np.errstate(divide='ignore', invalid='ignore'):
        aU = np.where(common, nO * aU_bin, 0.0).sum(1) / kept
        shares = kept / n[:, 0].sum(1), np.where(common, n[:, 1], 0).sum(1) / n[:, 1].sum(1)
    v = {'W': W.copy(), 'auc_O': aO, 'auc_U': aU, 'auc_C': (1 - W) * aO + W * aU,
         'O_share_kept': shares[0], 'U_share_kept': shares[1], 'bins_in_common': common.sum(1).astype(float)}
    for x in v.values():
        x[kept == 0] = np.nan
    return v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('counts')
    ap.add_argument('target')
    ap.add_argument('main_analysis')
    ap.add_argument('out')
    ap.add_argument('--reps', type=int, default=2000)
    a = ap.parse_args(argv)
    records, cats, log = [], [], []

    def say(line):
        print(line, flush=True)
        log.append(line)

    def need(cond, what):
        if not cond:
            raise SystemExit('%s; nothing written' % what)

    def table(name):
        with open(os.path.join(a.main_analysis, name), encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f, delimiter='\t'))

    def rec(estimand, subject, seed, quantity, st, n, cluster='user'):
        records.append(('gowalla', estimand, subject, str(seed), quantity) + tuple(st) + (n, cluster))

    # ---------- load: all 16 runs, or nothing
    tg = A.Target(a.target)
    n = class_numbers(G.load_target(a.target))
    need(np.array_equal(n.sum(2), tg.n['s1']), 'the candidate numbers differ from those of the main analysis')
    need(n[:, 1, -1].sum() == 0, 'U has locations in the class of degree 100 and more, which pools degrees')
    n_sha = hashlib.sha256(n.astype(np.int32).tobytes()).hexdigest()
    want = {(r['model'], int(r['seed'])): r['best_sha256'] for r in table('runs.tsv') if r['kind'] == 'E2'}
    runs = [(m, s) for m in A.MODELS for s in ((0,) if m == 'popularity' else SEEDS)]
    need(set(want) == set(runs), 'the main analysis has other E2 runs')
    n8, v, shas, differ = in_bins(n), {}, {}, {}
    for m, s in runs:
        name = '%s_s%d' % (m, s)
        d = os.path.join(a.counts, name)
        need(os.path.exists(os.path.join(d, 'meta.json')), 'no counts for ' + name)
        meta = A.read_json(os.path.join(d, 'meta.json'))
        src = meta['source']
        need(meta['passed'] is True and not meta['partial'] and meta['users'] == tg.Q and meta['classes'] == C.NC, name + ': incomplete')
        need(meta['target_files_sha256'] == tg.sha and meta['n_sha256'] == n_sha, name + ': target or candidate numbers')
        need(src.get('best_sha256', '') == want[(m, s)] and (m == 'popularity') == (src['model'] == 'popularity')
             and (m == 'popularity' or (src['K'], src['seed']) == (A.LAYERS[m], s)), name + ': not the run of the main analysis')
        path = os.path.join(d, 'class_counts.npz')
        need(G.sha256_file(path) == meta['files_sha256']['class_counts.npz'], name + ': class_counts.npz differs from its recorded sha256')
        with np.load(path, allow_pickle=False) as z:
            above, ties = z['above'].astype(np.int64), z['ties'].astype(np.int64)
        need((above + ties <= n * tg.npos[:, None, None]).all(), name + ': more candidates above or tied than exist')
        v[('S1', m, s)] = s1(n, above, ties, tg.npos)
        W = v[('S1', m, s)]['W']
        v[('S1S2', m, s)] = matched(n8, in_bins(above), in_bins(ties), tg.npos, W)
        v[('S1exact', m, s)] = matched(n, above, ties, tg.npos, W)
        shas[name] = meta['files_sha256']['class_counts.npz']
        differ[name] = meta['against_main_S1']['comparisons_that_differ']
    gap = np.abs(v[('S1exact', 'popularity', 0)]['auc_O'] - v[('S1exact', 'popularity', 0)]['auc_U'])
    need(np.nanmax(gap) < 1e-12, 'popularity has different AUCs on O and U at equal degree')
    say('%d runs, %d users, %d positives; candidate numbers per class equal in every run and as derived from the target' % (
        len(runs), tg.Q, len(tg.pos)))
    say('S1 comparisons that differ from the main scoring (rounding), over all runs: %d' % sum(differ.values()))
    say('popularity at equal degree: AUC on O equals AUC on U for every user')
    for est in ('S1',) + MATCHED:
        for m in A.MODELS:
            v[(est, m, 'mean')] = A.mean_of([v[(est, m, s)] for s in ((0,) if m == 'popularity' else SEEDS)])

    def pick(est, m, s):
        return v[(est, m, 0 if m == 'popularity' and s != 'mean' else s)]

    boots = {'user': A.Boot(np.arange(tg.Q), a.reps, 'gowalla|user'), 'home_cell': A.Boot(tg.home, a.reps, 'gowalla|home_cell')}

    def statistics(est, cluster):
        """(subject, seed) -> quantities, their replicates and the users kept, for models and pairs."""
        for m in A.MODELS:
            for s in ((0,) if m == 'popularity' else SEEDS) + ('mean',):
                yield (m, s) + boots[cluster].stats(A.model_cols(v[(est, m, s)], est), A.model_derive)
        for x, y in A.PAIRS:
            for s in SEEDS + ('mean',):
                yield ('%s-%s' % (x, y), s) + boots[cluster].stats(A.pair_cols(pick(est, x, s), pick(est, y, s), est), A.pair_derive)

    # ---------- S1 again, from the class counts: it must be the main analysis's S1
    old = {(r['subject'], r['seed'], r['quantity']): r for r in table('records.tsv') if r['estimand'] == 'E2_S1' and r['cluster'] == 'user'}
    old_cat = {(r['pair'], r['seed']): r['category'] for r in table('categories.tsv') if r['estimand'] == 'E2_S1' and r['cluster'] == 'user'}
    worst, compared = 0.0, 0
    for subject, s, st, _, _ in statistics('S1', 'user'):
        for k in st:
            r = old[(subject, str(s), k)]
            if a.reps == 2000:
                worst = max([worst] + [abs(x - float(r[b])) for x, b in zip(st[k], ('value', 'lo', 'hi'))])
            else:
                worst = max(worst, abs(st[k][0] - float(r['value'])))
            compared += 1
        if '-' in subject and a.reps == 2000:
            need(A.category(st['delta_O'], st['delta_target']) == old_cat[(subject, str(s))], 'S1 %s seed %s: another category' % (subject, s))
    need(worst < TOLERANCE, 'S1 differs from the main analysis by %g' % worst)
    say('S1 recomputed: %d records against the main analysis, largest difference %.1e' % (compared, worst))

    # ---------- the two matched estimands
    for est in MATCHED:
        any_run = v[(est, 'popularity', 0)]                          # candidate sets are the same in every run
        cov = ('W', 'O_share_kept', 'U_share_kept', 'bins_in_common')
        st, _, kept = boots['user'].stats({k: any_run[k] for k in cov}, A.same)
        for k in st:
            rec('E2_' + est, 'coverage', 'all', k, st[k], kept)
        rec('E2_' + est, 'coverage', 'all', 'users_dropped', (tg.Q - kept, np.nan, np.nan), tg.Q)
        for cluster in boots:
            for subject, s, st, R, kept in statistics(est, cluster):
                for k in st:
                    rec('E2_' + est, subject, s, k, st[k], kept, cluster)
                if '-' in subject:
                    cats.append(('E2_' + est, 'auc', subject, s, cluster, A.category(st['delta_O'], st['delta_target'])))

    # ---------- write
    os.makedirs(a.out, exist_ok=True)

    def write(name, head, rows):
        with open(os.path.join(a.out, name), 'w', encoding='utf-8', newline='\n') as f:
            f.write('\t'.join(head) + '\n')
            for r in rows:
                f.write('\t'.join('%.10g' % x if isinstance(x, float) else str(x) for x in r) + '\n')

    write('records.tsv', A.COLUMNS, records)
    write('categories.tsv', ('estimand', 'metric', 'pair', 'seed', 'cluster', 'category'), cats)
    r = {(x[1], x[2], x[3], x[4], x[9]): x[5:8] for x in records}
    c = {(x[0], x[2], str(x[3]), x[4]): x[5] for x in cats}
    lines = ['# Gowalla, post hoc: nearby candidates matched on training degree', '',
             'Seed means, 95% intervals over users, unadjusted. Last columns: outcome, seeds with the same outcome, outcome by home cell.', '']
    for est in ['E2_' + e for e in MATCHED]:
        lines += ['## %s: O candidates kept %.3f, users dropped %d' % (est, r[(est, 'coverage', 'all', 'O_share_kept', 'user')][0],
                                                                       r[(est, 'coverage', 'all', 'users_dropped', 'user')][0]), '',
                  '| pair | delta_O | delta_U | delta_target | outcome | seeds | home cells |', '|---|---|---|---|---|---|---|']
        for x, y in A.PAIRS:
            p = '%s-%s' % (x, y)
            cell = ['%+.5f [%+.5f, %+.5f]' % r[(est, p, 'mean', q, 'user')] for q in ('delta_O', 'delta_U', 'delta_target')]
            o = c[(est, p, 'mean', 'user')]
            lines.append('| %s | %s | %s | %d/5 | %s |' % (p, ' | '.join(cell), o, sum(c[(est, p, str(s), 'user')] == o for s in SEEDS),
                                                          c[(est, p, 'mean', 'home_cell')]))
        lines += ['', '| model | AUC on O | AUC on U |', '|---|---|---|']
        lines += ['| %s | %.4f | %.4f |' % (m, r[(est, m, 'mean', 'auc_O', 'user')][0], r[(est, m, 'mean', 'auc_U', 'user')][0]) for m in A.MODELS] + ['']
    with open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))
    G.write_json(os.path.join(a.out, 'analysis.json'), {
        'definitions': 'GOWALLA_POSTHOC_20261211.md', 'reps': a.reps, 'target_files_sha256': tg.sha, 'numpy': np.__version__,
        'class_numbers_sha256': n_sha, 'inputs_sha256': shas, 'comparisons_that_differ_from_main_S1': differ,
        'largest_difference_from_main_S1': worst,
        'code_sha256': G.sha256_files([os.path.abspath(p) for p in (__file__, A.__file__, C.__file__, G.__file__)])})
    say('wrote %d records and %d categories' % (len(records), len(cats)))
    with open(os.path.join(a.out, 'analysis.log'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
