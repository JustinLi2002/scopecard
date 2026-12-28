"""Analysis of the Gowalla experiment with SimpleX and BSPM-EM added (GOWALLA_EXPANSION_DESIGN.md).

Six models and their 15 pairs under the definitions, the bootstrap resamples and the outcome names of the earlier
study, whose programs are imported unchanged: scripts/analyze_gowalla.py (E2_primary, E2_S1, E2_S2, E2_S3, E1 and
the training side) and scripts/analyze_gowalla_local.py (E2_S1S2, E2_S1exact). A pair A-B is always A minus B.
SimpleX has the seeds 0 to 4 in E1 and E2. BSPM-EM has no seed, like popularity: its one run stands against every
seed of the other model; popularity against BSPM-EM is a single comparison.

Checks: every run is complete, on the same target, with the configuration of the design, and the scored checkpoint
is the selected one; the candidate numbers of every user equal those derived here from the target; the counts by
degree add up to S1; every record and outcome of the four earlier models equals the earlier study's. If one fails,
nothing is written.

usage: python -I analyze_more.py --new RUNS --old RUNS --counts DIR --target DIR --main DIR --posthoc DIR --out DIR
                                 [--reps 2000] [--joint 10000]
       python -I analyze_more.py --earlier --old RUNS --counts DIR --target DIR --main DIR --posthoc DIR
  --new      <gate|E1|E2>/<model>_s<seed> of this study
  --old      E1 and E2 runs of the earlier study;  --counts  its class counts
  --main, --posthoc   the earlier study's two analyses
  --earlier  before the new runs exist: only the four earlier models, compared with the earlier study; writes nothing
Writes records.tsv, categories.tsv, joint.tsv, runs.tsv, summary.md, analysis.json and analysis.log.
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'scripts')]
import analyze_gowalla as A  # noqa: E402
import analyze_gowalla_local as AL  # noqa: E402
import gowalla_common as G  # noqa: E402
import joint_auc as J  # noqa: E402
import more_models as M  # noqa: E402

NEW = ('simplex', 'bspm')
MODELS = A.MODELS + NEW
SINGLE = ('popularity', 'bspm')                                            # one run, no seed
SEEDS = A.E2_SEEDS[1]
PAIRS = A.PAIRS + tuple(('bspm', m) for m in ('simplex', 'lgcn3', 'lgcn2', 'mf', 'popularity')) \
    + tuple(('simplex', m) for m in ('lgcn3', 'lgcn2', 'mf', 'popularity'))
PUBLISHED = {'simplex': (0.1872, 0.1557), 'bspm': (0.1920, 0.1597)}        # Recall@20, NDCG@20
CONFIG = {'simplex': M.SIMPLEX, 'bspm': M.BSPM_EM}
GATE = 0.003                                                               # largest distance from the published Recall@20
ESTIMANDS = A.ESTIMANDS + AL.MATCHED
OUTCOMES = ('resolved_same_sign', 'reversal', 'no_longer_resolved', 'newly_resolved', 'unresolved_in_both')


def seeds_of(*models):
    return (0,) if all(m in SINGLE for m in models) else SEEDS


def need(cond, what):
    if not cond:
        raise SystemExit('%s; nothing written' % what)


def table(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def class_counts(d, name, tg, n, n_sha):
    """(meta, above, ties) of one folder with class_counts.npz, after its checks."""
    meta = A.read_json(os.path.join(d, 'meta.json'))
    need(meta['passed'] is True and meta['users'] == tg.Q and meta['classes'] == AL.C.NC, name + ': counts by degree incomplete')
    need(meta['target_files_sha256'] == tg.sha and meta['n_sha256'] == n_sha, name + ': target or candidate numbers by degree')
    path = os.path.join(d, 'class_counts.npz')
    need(G.sha256_file(path) == meta['files_sha256']['class_counts.npz'], name + ': class_counts.npz differs from its recorded sha256')
    with np.load(path, allow_pickle=False) as z:
        above, ties = z['above'].astype(np.int64), z['ties'].astype(np.int64)
    need((above + ties <= n * tg.npos[:, None, None]).all(), name + ': more candidates above or tied than exist')
    return meta, above, ties


def load_new(runs, kind, model, seed, tg):
    """(u, score meta, run meta) of one run of a new model, as analyze_gowalla.load_run."""
    name = '%s/%s_s%d' % (kind, model, seed)
    d = os.path.join(runs, kind, '%s_s%d' % (model, seed))
    tm, sm = A.read_json(os.path.join(d, 'meta.json')), A.read_json(os.path.join(d, 'score', 'meta.json'))
    src = sm['source']
    need(tm['model'] == src['model'] == model and tm['kind'] == kind, name + ': another model or kind')
    need(tm['target_files_sha256'] == tg.sha, name + ': another build of the target')
    need(tm['config'] == CONFIG[model], name + ': not the configuration of the design')
    if model == 'simplex':
        need(tm['seed'] == src['seed'] == seed, name + ': another seed')
        need(tm['stopped'] in ('early_stopping', 'max_epochs'), name + ': training did not finish')
        need(src['best_sha256'] == tm['best_sha256'] and src['epoch'] == tm['best_epoch'], name + ': the scored checkpoint is not the selected one')
    else:
        need(src['factors_sha256'] == tm['factors_sha256'], name + ': the scored factors are not those of the run')
    return A.load_score(os.path.join(d, 'score'), kind, tg), sm, tm


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ('old', 'counts', 'target', 'main', 'posthoc'):
        ap.add_argument('--' + x, required=True)
    ap.add_argument('--new')
    ap.add_argument('--out')
    ap.add_argument('--earlier', action='store_true')
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--joint', type=int, default=J.REPS)
    a = ap.parse_args(argv)
    if not a.earlier and not (a.new and a.out):
        ap.error('--new and --out are needed')
    new, models, pairs = ((), A.MODELS, A.PAIRS) if a.earlier else (NEW, MODELS, PAIRS)
    records, cats, runs_table, log, shas = [], [], [], [], {}

    def say(line):
        print(line, flush=True)
        log.append(line)

    def rec(estimand, subject, seed, quantity, st, n, cluster='user'):
        records.append(('gowalla', estimand, subject, str(seed), quantity) + tuple(st) + (n, cluster))

    # ---------- load: every run, or nothing
    want = [(kind, m, s) for kind in ('E1', 'E2') for m in models for s in seeds_of(m)]
    missing = [(k, m, s) for k, m, s in want if not os.path.exists(os.path.join(a.new if m in NEW else a.old, k, '%s_s%d' % (m, s), 'score', 'meta.json'))]
    need(not missing, 'missing runs: %s' % missing)
    tg = A.Target(a.target)
    n = AL.class_numbers(G.load_target(a.target))
    need(np.array_equal(n.sum(2), tg.n['s1']), 'the candidate numbers by degree do not add up to S1')
    need(n[:, 1, -1].sum() == 0, 'U has locations in the class of degree 100 and more, which pools degrees')
    n_sha, n8 = hashlib.sha256(n.astype(np.int32).tobytes()).hexdigest(), AL.in_bins(n)
    e1, v = {}, {}
    for kind, m, s in want:
        name = '%s/%s_s%d' % (kind, m, s)
        if m in NEW:
            u, sm, tm = load_new(a.new, kind, m, s, tg)
        else:
            u, sm, tm = A.load_run(a.old, kind, m, s, tg)
        shas[name], tm = dict(sm['files_sha256']), tm or {}
        runs_table.append([kind, m, s, tm.get('stopped', ''), tm.get('epochs_run', ''), tm.get('best_epoch', ''),
                           tm.get('best_valid_ndcg20' if m in NEW else 'best_valid_recall20', ''),
                           tm.get('train_seconds', tm.get('fit_seconds', '')), sm['seconds'], tm.get('device', sm['device']),
                           tm.get('best_sha256', tm.get('factors_sha256', ''))])
        if kind == 'E1':
            e1[(m, s)] = A.o_values(u)
            continue
        for est in A.ESTIMANDS:
            v[(est, m, s)] = A.user_values(u, est)
        d = os.path.join(a.new, kind, '%s_s%d' % (m, s), 'score') if m in NEW else os.path.join(a.counts, '%s_s%d' % (m, s))
        meta, above, ties = class_counts(d, name, tg, n, n_sha)
        if m in NEW:
            need(np.array_equal(above.sum(2), u['s1_above']) and np.array_equal(ties.sum(2), u['s1_ties']), name + ': the counts by degree do not add up to S1')
        else:
            need(not meta['partial'] and meta['source'].get('best_sha256', '') == tm.get('best_sha256', ''), name + ': counts by degree of another run')
        shas[name]['class_counts.npz'] = meta['files_sha256']['class_counts.npz']
        W = AL.s1(n, above, ties, tg.npos)['W']
        v[('S1S2', m, s)] = AL.matched(n8, AL.in_bins(above), AL.in_bins(ties), tg.npos, W)
        v[('S1exact', m, s)] = AL.matched(n, above, ties, tg.npos, W)
    x = v[('S1exact', 'popularity', 0)]
    need(np.nanmax(np.abs(x['auc_O'] - x['auc_U'])) < 1e-12, 'popularity has different AUCs on O and U at equal degree')
    say('%d runs of %d models loaded; %d users, %d positives; every run agrees with target %s' % (len(want), len(models), tg.Q, len(tg.pos), tg.sha[:12]))
    for m in models:
        for est in ESTIMANDS:
            v[(est, m, 'mean')] = A.mean_of([v[(est, m, s)] for s in seeds_of(m)])
        e1[(m, 'mean')] = A.mean_of([e1[(m, s)] for s in seeds_of(m)])

    def pick(values, m, s, *est):
        return values[est + (m, 0 if m in SINGLE and s != 'mean' else s)]

    # ---------- E2: every estimand
    boots = {'user': A.Boot(np.arange(tg.Q), a.reps, 'gowalla|user'), 'home_cell': A.Boot(tg.home, a.reps, 'gowalla|home_cell')}
    for est in ESTIMANDS:
        name, any_run = 'E2_' + est, v[(est, 'popularity', 0)]             # candidate sets are the same in every run
        cov = ('W', 'O_share_kept', 'U_share_kept', 'bins_in_common') if est in AL.MATCHED else ('W', 'n_O', 'n_U', 'O_share_kept')
        st, _, kept = boots['user'].stats({k: any_run[k] for k in cov if k in any_run}, A.same)
        for k in st:
            rec(name, 'coverage', 'all', k, st[k], kept)
        rec(name, 'coverage', 'all', 'users_dropped', (tg.Q - kept, np.nan, np.nan), tg.Q)
        for cluster, boot in boots.items():
            for m in models:
                for s in seeds_of(m) + ('mean',):
                    st, _, kept = boot.stats(A.model_cols(v[(est, m, s)], est), A.model_derive)
                    for k in st:
                        rec(name, m, s, k, st[k], kept, cluster)
            for x, y in pairs:
                pair = '%s-%s' % (x, y)
                for s in seeds_of(x, y) + ('mean',):
                    st, R, kept = boot.stats(A.pair_cols(pick(v, x, s, est), pick(v, y, s, est), est), A.pair_derive)
                    for k in st:
                        rec(name, pair, s, k, st[k], kept, cluster)
                    if est in A.ESTIMANDS:
                        rec(name, pair, s, 'delta_O_sign_flips',
                            (float(np.mean(np.sign(R['delta_O']) != np.sign(st['delta_O'][0]))), np.nan, np.nan), kept, cluster)
                    dO, dT, margin = (st[k][0] for k in ('delta_O', 'delta_target', 'margin'))
                    need(abs(dT) <= 1e-12 or (margin > 0) == (dO * dT < 0), '%s %s seed %s: the margin and the signs disagree' % (name, pair, s))
                    cats.append((name, 'auc', pair, s, cluster, A.category(st['delta_O'], st['delta_target'])))
                    if est == 'primary':
                        for k in ('recall', 'ndcg'):
                            cats.append((name, k, pair, s, cluster, A.category(st['delta_%s_O' % k], st['delta_%s_C' % k])))
        say('%s done' % name)

    # ---------- E1 and the training side (E2 minus E1, over O)
    for cluster, boot in boots.items():
        for m in models:
            for s in seeds_of(m) + ('mean',):
                st, _, kept = boot.stats(e1[(m, s)], A.same)
                for k in st:
                    rec('E1_benchmark', m, s, k, st[k], kept, cluster)
            d = {s: {k: v[('primary', m, s)][k] - e1[(m, s)][k] for k in ('auc_O', 'recall_O', 'ndcg_O')} for s in seeds_of(m)}
            d['mean'] = A.mean_of([d[s] for s in seeds_of(m)])
            for s in d:
                st, _, kept = boot.stats(d[s], A.same)
                for k in st:
                    rec('training_side', m, s, k, st[k], kept, cluster)
        for x, y in pairs:
            for s in seeds_of(x, y) + ('mean',):
                va, vb = pick(e1, x, s), pick(e1, y, s)
                st, _, kept = boot.stats({k: va[k] - vb[k] for k in va}, A.same)
                for k, q in (('auc_O', 'delta_O'), ('recall_O', 'delta_recall_O'), ('ndcg_O', 'delta_ndcg_O')):
                    rec('E1_benchmark', '%s-%s' % (x, y), s, q, st[k], kept, cluster)

    # ---------- reproduction gate; its runs enter no estimand
    for m in new:
        g = A.read_json(os.path.join(a.new, 'gate', m + '_s0', 'meta.json'))
        need(g['model'] == m and g['kind'] == 'gate' and g['config'] == CONFIG[m] and g['target_files_sha256'] == tg.sha, 'gate: another run of ' + m)
        for k, x in (('recall_test', g['gate_recall20']), ('ndcg_test', g['gate_ndcg20']),
                     ('recall_minus_published', g['gate_recall20'] - PUBLISHED[m][0]), ('ndcg_minus_published', g['gate_ndcg20'] - PUBLISHED[m][1])):
            rec('gate', m, 0, k, (x, np.nan, np.nan), tg.Q)
        need(abs(g['gate_recall20'] - PUBLISHED[m][0]) <= GATE + 1e-12, 'gate: %s is %.4f from the published Recall@20' % (m, g['gate_recall20'] - PUBLISHED[m][0]))

    # ---------- the four earlier models again: the same records and outcomes
    R = {(r[1], r[2], r[3], r[4], r[9]): r for r in records}
    need(len(R) == len(records), 'a record appears twice')
    C = {tuple(str(x) for x in c[:5]): c[5] for c in cats}
    worst, compared = 0.0, 0
    for folder in (a.main, a.posthoc):
        for r in table(os.path.join(folder, 'records.tsv')):
            if r['estimand'] == 'gate':
                continue
            mine = R.get((r['estimand'], r['subject'], r['seed'], r['quantity'], r['cluster']))
            need(mine is not None and mine[8] == int(r['n_queries']), 'no record like the earlier %s' % r)
            for k, x in (('value', mine[5]), ('lo', mine[6]), ('hi', mine[7])):
                y = float(r[k])
                need(np.isnan(x) == np.isnan(y), 'another record than the earlier %s' % r)
                if not np.isnan(y) and (k == 'value' or a.reps == 2000) and r['quantity'] != 'delta_O_sign_flips':
                    worst = max(worst, abs(x - y) / max(1.0, abs(y)))
                    compared += 1
        for r in table(os.path.join(folder, 'categories.tsv')):
            key = (r['estimand'], r['metric'], r['pair'], r['seed'], r['cluster'])
            need(key in C and (a.reps != 2000 or C[key] == r['category']), 'another outcome than the earlier %s' % r)
    need(worst < 1e-9, 'the earlier records differ by up to %g' % worst)
    say('the four earlier models: %d numbers equal the earlier records, largest difference %.1e' % (compared, worst))
    if a.earlier:
        return

    # ---------- write
    os.makedirs(a.out, exist_ok=True)

    def write(name, head, rows):
        with open(os.path.join(a.out, name), 'w', encoding='utf-8', newline='\n') as f:
            f.write('\t'.join(head) + '\n')
            for r in rows:
                f.write('\t'.join('%.10g' % x if isinstance(x, float) else str(x) for x in r) + '\n')

    write('records.tsv', A.COLUMNS, records)
    write('categories.tsv', ('estimand', 'metric', 'pair', 'seed', 'cluster', 'category'), cats)
    write('runs.tsv', ('kind', 'model', 'seed', 'stopped', 'epochs_run', 'best_epoch', 'best_valid', 'train_seconds', 'score_seconds', 'device', 'sha256'), runs_table)

    # simultaneous intervals over the differences on O, on the target and between them, for all 15 pairs
    J.REPS = a.joint
    mean = {m: v[('primary', m, 'mean')] for m in MODELS}
    X = np.column_stack([mean[x][k] - mean[y][k] for x, y in PAIRS for k in ('auc_O', 'auc_C')])
    joint = J.check('Gowalla', X, PAIRS, Path(a.out) / 'records.tsv', ('gowalla', 'E2_primary', 'user'))
    write('joint.tsv', J.FIELDS, joint)
    say('%d simultaneous intervals, %d draws, critical value %s' % (len(joint), a.joint, joint[0][9]))

    with open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(summary(R, C, joint))
    G.write_json(os.path.join(a.out, 'analysis.json'), {
        'design': 'GOWALLA_EXPANSION_DESIGN.md', 'reps': a.reps, 'joint_reps': a.joint, 'target_files_sha256': tg.sha, 'numpy': np.__version__,
        'inputs_sha256': shas, 'largest_difference_from_the_earlier_records': worst, 'numbers_compared_with_the_earlier_records': compared,
        'code_sha256': G.sha256_files([os.path.abspath(p) for p in (__file__, A.__file__, AL.__file__, J.__file__, G.__file__, M.__file__)])})
    say('wrote %d records and %d outcomes' % (len(records), len(cats)))
    with open(os.path.join(a.out, 'analysis.log'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(log) + '\n')


def summary(R, C, joint):
    """The reading of the design, section by section, from the records (seed means, intervals over users)."""
    def g(est, subject, q, seed='mean', cluster='user'):
        return R[(est, subject, str(seed), q, cluster)][5:8]

    def ci(t, d=5):
        return '%+.*f [%+.*f, %+.*f]' % (d, t[0], d, t[1], d, t[2])
    names = ['%s-%s' % p for p in PAIRS]
    old = set(names[:len(A.PAIRS)])
    L = ['# Gowalla with SimpleX and BSPM-EM', '',
         'Seed means and 95% intervals over users, unadjusted unless stated. Post hoc: chosen after the results of the first four models.', '',
         '## Reproduction', '', '| model | Recall@20 | published | NDCG@20 | published |', '|---|---|---|---|---|']
    L += ['| %s | %.4f | %.4f | %.4f | %.4f |' % (m, g('gate', m, 'recall_test', 0)[0], PUBLISHED[m][0], g('gate', m, 'ndcg_test', 0)[0], PUBLISHED[m][1]) for m in NEW]
    L += ['', '## Models', '', '| model | E1 AUC on O | E2 AUC on O | on U | on the target | E1 Recall@20 | E2 Recall@20 on O | on the target | added places in the top 20 |',
          '|---|---|---|---|---|---|---|---|---|']
    for m in MODELS:
        L.append('| %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.2f |' % (
            (m, g('E1_benchmark', m, 'auc_O')[0]) + tuple(g('E2_primary', m, k)[0] for k in ('auc_O', 'auc_U', 'auc_C'))
            + (g('E1_benchmark', m, 'recall_O')[0],) + tuple(g('E2_primary', m, k)[0] for k in ('recall_O', 'recall_C', 'u_in_top20'))))
    L += ['', '## Outcomes by estimand (15 pairs; in brackets the 9 pairs with a new model)', '', '| estimand | ' + ' | '.join(OUTCOMES) + ' | smaller on the target |',
          '|---' * (len(OUTCOMES) + 2) + '|']
    for est, metric in [('E2_' + e, 'auc') for e in ESTIMANDS] + [('E2_primary', 'recall'), ('E2_primary', 'ndcg')]:
        o = {p: C[(est, metric, p, 'mean', 'user')] for p in names}
        k = ('delta_O', 'delta_target') if metric == 'auc' else ('delta_%s_O' % metric, 'delta_%s_C' % metric)
        less = [p for p in names if abs(g(est, p, k[1])[0]) < abs(g(est, p, k[0])[0])]
        L.append('| %s, %s | ' % (est, metric) + ' | '.join('%d (%d)' % (sum(x == y for x in o.values()), sum(o[p] == y for p in names if p not in old)) for y in OUTCOMES)
                 + ' | %d (%d) |' % (len(less), sum(p not in old for p in less)))
    for est in ['E2_' + e for e in ESTIMANDS]:
        L += ['', '## %s: users dropped %d' % (est, g(est, 'coverage', 'users_dropped', 'all')[0]), '',
              '| pair | on O | on U | on the target | target / O | outcome | seeds that agree | by home cell |', '|---' * 8 + '|']
        for p, (x, y) in zip(names, PAIRS):
            d, t, o = g(est, p, 'delta_O'), g(est, p, 'delta_target'), C[(est, 'auc', p, 'mean', 'user')]
            s = seeds_of(x, y)
            L.append('| %s | %s | %s | %s | %+.3f | %s | %d/%d | %s |' % (
                p, ci(d), ci(g(est, p, 'delta_U')), ci(t), t[0] / d[0], o, sum(C[(est, 'auc', p, str(k), 'user')] == o for k in s), len(s),
                C[(est, 'auc', p, 'mean', 'home_cell')]))
    L += ['', '## Recall@20', '', '| pair | on O | on the target | outcome | seeds that agree |', '|---' * 5 + '|']
    for p, (x, y) in zip(names, PAIRS):
        o, s = C[('E2_primary', 'recall', p, 'mean', 'user')], seeds_of(x, y)
        L.append('| %s | %s | %s | %s | %d/%d |' % (p, ci(g('E2_primary', p, 'delta_recall_O'), 4), ci(g('E2_primary', p, 'delta_recall_C'), 4), o,
                                                  sum(C[('E2_primary', 'recall', p, str(k), 'user')] == o for k in s), len(s)))
    L += ['', '## Simultaneous 95% intervals (45 contrasts, seed means, users resampled)', '', '| pair | quantity | estimate | interval | excludes zero |', '|---' * 5 + '|']
    L += ['| %s | %s | %+.5f | [%+.5f, %+.5f] | %s |' % (r[1], r[2], float(r[3]), float(r[4]), float(r[5]), 'yes' if r[6] else 'no') for r in joint]
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
