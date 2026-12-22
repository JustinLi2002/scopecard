"""Format the Gowalla analysis into summary.md (MEASURED_C_GOWALLA_DESIGN.md Section 7).

No new numbers: every value printed is a record of records.tsv or a row of categories.tsv and
runs.tsv; a seed range is the smallest and the largest of a quantity's per-seed records.

usage: python -I summarize_gowalla.py <analysis dir>       (the output folder of analyze_gowalla.py)
"""
import csv
import json
import os
import sys

MODELS = ('popularity', 'mf', 'lgcn2', 'lgcn3')
NAMES = {'popularity': 'popularity', 'mf': 'MF (K = 0)', 'lgcn2': 'LightGCN K = 2', 'lgcn3': 'LightGCN K = 3'}
SHORT = {'popularity': 'popularity', 'mf': 'MF', 'lgcn2': 'K = 2', 'lgcn3': 'K = 3'}
ESTIMANDS = ('E2_primary', 'E2_S1', 'E2_S2', 'E2_S3')
TITLES = {'E2_primary': 'primary', 'E2_S1': 'S1, local candidates', 'E2_S2': 'S2, degree-matched',
          'E2_S3': 'S3, co-located duplicates removed'}


def rows(d, name):
    with open(os.path.join(d, name), encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


class Records:
    def __init__(self, d):
        self.r, self.order = {}, []
        for x in rows(d, 'records.tsv'):
            k = (x['estimand'], x['subject'], x['seed'], x['quantity'], x['cluster'])
            if k in self.r:
                raise SystemExit('duplicated record %s' % (k,))
            self.r[k] = (float(x['value']), float(x['lo']), float(x['hi']), int(x['n_queries']))
            if k[:3] not in self.order:
                self.order.append(k[:3])
        self.cat = {(x['estimand'], x['metric'], x['pair'], x['seed'], x['cluster']): x['category'].replace('_', ' ')
                    for x in rows(d, 'categories.tsv')}

    def get(self, est, subject, seed, q, cluster='user'):
        return self.r[(est, subject, str(seed), q, cluster)]

    def seeds(self, est, subject):
        """Seeds of a subject, 'mean' last."""
        return [k[2] for k in self.order if k[:2] == (est, subject)]

    def pairs(self, est):
        out = []
        for e, s, _ in self.order:
            if e == est and '-' in s and s not in out:
                out.append(s)
        return out

    def cell(self, est, subject, seed, q, digits=4, signed=False, cluster='user'):
        v, lo, hi, _ = self.get(est, subject, seed, q, cluster)
        f = '%%%s.%df' % ('+' if signed else '', digits)
        return (f + ' [' + f + ', ' + f + ']') % (v, lo, hi)

    def spread(self, est, subject, q, digits=4, signed=False):
        """Smallest and largest per-seed value; empty for a subject without seeds."""
        vs = [self.get(est, subject, s, q)[0] for s in self.seeds(est, subject) if s not in ('mean', 'all')]
        if len(vs) < 2:
            return ''
        f = '%%%s.%df' % ('+' if signed else '', digits)
        return (f + ' to ' + f) % (min(vs), max(vs))

    def agree(self, est, metric, pair, cluster='user'):
        """How many seeds fall in the seed mean's category."""
        want = self.cat[(est, metric, pair, 'mean', cluster)]
        ss = [s for s in self.seeds(est, pair) if s != 'mean']
        return '%d of %d' % (sum(self.cat[(est, metric, pair, s, cluster)] == want for s in ss), len(ss))


def pair_name(p):
    a, b = p.split('-')
    return '%s − %s' % (SHORT[a], SHORT[b])


def table(out, head, body):
    out.append('| ' + ' | '.join(head) + ' |')
    out.append('|' + '---|' * len(head))
    out.extend('| ' + ' | '.join(str(x) for x in r) + ' |' for r in body)
    out.append('')


def main(d):
    R = Records(d)
    with open(os.path.join(d, 'analysis.json'), encoding='utf-8') as f:
        info = json.load(f)
    P = 'E2_primary'
    pairs = R.pairs(P)
    out = ['# Gowalla measured c: summary of records', '',
           'Tier %d, %d bootstrap replicates. Square brackets are 95%% bootstrap intervals over users with the trained '
           'seeds held fixed; they are per pair and per estimand, **unadjusted** across the pairs and the estimands. '
           'K = 3 − K = 2 is the one pair designated in advance (Section 6). '
           'Seed means cover seeds %s in E2 and on the training side, and seeds 0–4 in E1; "seeds" gives the smallest and '
           'the largest per-seed value.' % (info['tier'], info['reps'], {1: '0–4', 2: '0–2'}[info['tier']]), '']

    gate = [m for m in ('lgcn3', 'lgcn2') if ('gate', m, '0', 'recall_test', 'user') in R.r]
    if gate:
        out += ['## Reproduction gate (seed 0, official protocol; enters no estimand)', '']
        table(out, ['model', 'Recall@20', 'minus published', 'NDCG@20', 'minus published', 'best epoch'],
              [[NAMES[m], '%.4f' % R.get('gate', m, 0, 'recall_test')[0], '%+.4f' % R.get('gate', m, 0, 'recall_minus_published')[0],
                '%.4f' % R.get('gate', m, 0, 'ndcg_test')[0], '%+.4f' % R.get('gate', m, 0, 'ndcg_minus_published')[0],
                '%d' % R.get('gate', m, 0, 'best_epoch')[0]] for m in gate])

    out += ['## Runs', '']
    table(out, ['experiment', 'model', 'seed', 'stopped by', 'epochs', 'best epoch', 'best validation Recall@20'],
          [[x['kind'], NAMES[x['model']], x['seed'], x['stopped'].replace('_', ' '), x['epochs_run'], x['best_epoch'],
            '%.4f' % float(x['best_valid_recall20'])] for x in rows(d, 'runs.tsv') if x['model'] != 'popularity'])

    out += ['## Magnitude: per-user AUC on the declared target (E2 primary, seed means)', '']
    table(out, ['model', 'AUC over O', 'AUC over U', 'U − O', 'U − O, seeds', 'AUC over C', 'C − O'],
          [[NAMES[m], R.cell(P, m, 'mean', 'auc_O'), R.cell(P, m, 'mean', 'auc_U'), R.cell(P, m, 'mean', 'auc_U_minus_O', 5, True),
            R.spread(P, m, 'auc_U_minus_O', 5, True), R.cell(P, m, 'mean', 'auc_C'), R.cell(P, m, 'mean', 'auc_C_minus_O', 5, True)]
           for m in MODELS])

    out += ['## Magnitude: top-20 lists (secondary; no identification claim)', '']
    for q, label in (('recall', 'Recall@20'), ('ndcg', 'NDCG@20')):
        table(out, ['model', label + ' over O', label + ' over C', 'C − O', 'C − O, seeds'],
              [[NAMES[m], R.cell(P, m, 'mean', q + '_O'), R.cell(P, m, 'mean', q + '_C'),
                R.cell(P, m, 'mean', q + '_C_minus_O', 5, True), R.spread(P, m, q + '_C_minus_O', 5, True)] for m in MODELS])
    table(out, ['model', 'U locations in the top 20 (mean number)', 'users with at least one',
                'share of (user, positive) pairs in the top 20 over O that leave it over C'],
          [[NAMES[m], R.cell(P, m, 'mean', 'u_in_top20', 3), R.cell(P, m, 'mean', 'any_u_in_top20'),
            R.cell(P, m, 'mean', 'top20_dropped')] for m in MODELS])

    out += ['## Pairs, AUC (E2 primary): every seed and the seed mean', '']
    for p in pairs:
        out += ['**%s**%s' % (pair_name(p), '  (primary pair)' if p == pairs[0] else '  (unadjusted)'), '']
        body = []
        for s in R.seeds(P, p):
            c = [R.cell(P, p, s, q, 5, True) for q in ('delta_O', 'delta_U', 'delta_U_minus_O', 'delta_target', 'c')]
            body.append([s] + c + ['%.5f' % R.get(P, p, s, 'c_star')[0], R.cell(P, p, s, 'margin', 5, True),
                                   '%.3f' % R.get(P, p, s, 'delta_O_sign_flips')[0], '%+.1e' % R.get(P, p, s, 'cov_W_c')[0],
                                   R.cat[(P, 'auc', p, s, 'user')]])
        table(out, ['seed', 'Δ_O', 'Δ_U', 'Δ_U − Δ_O', 'Δ_target', 'c', 'c*', 'margin to break-even', 'Δ_O sign flips',
                    'Cov(W, c)', 'category'], body)
    out += ['A positive margin means Δ_target and Δ_O have opposite signs. "Δ_O sign flips" is the share of replicates in which '
            'Δ_O has the other sign; unless it is near zero, the interval of the margin mixes both signs. c* is an absolute value, '
            'whose replicates fold at zero, so it is printed without an interval.', '']

    for q, label in (('recall', 'Recall@20'), ('ndcg', 'NDCG@20')):
        out += ['## Pairs, %s (secondary): every seed and the seed mean' % label, '']
        table(out, ['pair', 'seed', 'Δ over O', 'Δ over C', 'change, C − O', 'category'],
              [[pair_name(p), s, R.cell(P, p, s, 'delta_%s_O' % q, 5, True), R.cell(P, p, s, 'delta_%s_C' % q, 5, True),
                R.cell(P, p, s, 'delta_%s_C_minus_O' % q, 5, True), R.cat[(P, q, p, s, 'user')]]
               for p in pairs for s in R.seeds(P, p)])
    out += ['## Pairs, U intrusion (secondary): every seed and the seed mean', '']
    table(out, ['pair', 'seed', 'Δ mean number of U locations in the top 20', 'Δ share of users with at least one',
                'Δ share of top-20 pairs over O that leave it over C'],
          [[pair_name(p), s, R.cell(P, p, s, 'delta_u_in_top20', 3, True), R.cell(P, p, s, 'delta_any_u_in_top20', 4, True),
            R.cell(P, p, s, 'delta_top20_dropped', 4, True)] for p in pairs for s in R.seeds(P, p)])

    out += ['## Sensitivity S1–S3 (seed means)', '', 'Coverage:', '']
    body = []
    for e in ESTIMANDS:
        one = lambda q: '%.4f' % R.get(e, 'coverage', 'all', q)[0] if (e, 'coverage', 'all', q, 'user') in R.r else ''
        num = lambda q: '%.1f' % R.get(e, 'coverage', 'all', q)[0] if (e, 'coverage', 'all', q, 'user') in R.r else ''
        body.append([TITLES[e], R.get(e, 'coverage', 'all', 'W')[3], '%d' % R.get(e, 'coverage', 'all', 'users_dropped')[0],
                     num('n_O'), num('n_U'), one('W'), one('O_share_kept')])
    table(out, ['estimand', 'users kept', 'users dropped', 'O candidates per user', 'U candidates per user',
                'mean mixture weight W', 'mean share of O candidates kept'], body)
    table(out, ['model'] + ['AUC U − O, ' + TITLES[e] for e in ESTIMANDS],
          [[NAMES[m]] + [R.cell(e, m, 'mean', 'auc_U_minus_O', 5, True) for e in ESTIMANDS] for m in MODELS])
    table(out, ['pair', 'estimand', 'Δ_O', 'Δ_U', 'Δ_target', 'margin to break-even', 'category', 'seeds in that category'],
          [[pair_name(p), TITLES[e]] + [R.cell(e, p, 'mean', q, 5, True) for q in ('delta_O', 'delta_U', 'delta_target', 'margin')]
           + [R.cat[(e, 'auc', p, 'mean', 'user')], R.agree(e, 'auc', p)] for p in pairs for e in ESTIMANDS])
    out += ['Section 5: when an O–U difference, or a reversal, vanishes under S2, it is reported as a rarity effect, meaning that '
            'the result is sensitive to degree composition. Rarity is not claimed to be the mechanism.', '']

    out += ['## Clustering by home cell (E2 primary, seed means)', '']
    table(out, ['pair', 'clusters', 'Δ_O', 'Δ_U', 'Δ_target', 'margin to break-even', 'category'],
          [[pair_name(p), cl.replace('_', ' ')] + [R.cell(P, p, 'mean', q, 5, True, cl) for q in ('delta_O', 'delta_U', 'delta_target', 'margin')]
           + [R.cat[(P, 'auc', p, 'mean', cl)]] for p in pairs for cl in ('user', 'home_cell')])

    out += ['## E1, the benchmark as published (over O)', '']
    table(out, ['model', 'seed', 'AUC over O', 'Recall@20', 'NDCG@20'],
          [[NAMES[m], s] + [R.cell('E1_benchmark', m, s, q) for q in ('auc_O', 'recall_O', 'ndcg_O')]
           for m in MODELS for s in R.seeds('E1_benchmark', m)])
    table(out, ['pair', 'seed', 'Δ AUC', 'Δ Recall@20', 'Δ NDCG@20'],
          [[pair_name(p), s] + [R.cell('E1_benchmark', p, s, q, 5, True) for q in ('delta_O', 'delta_recall_O', 'delta_ndcg_O')]
           for p in pairs for s in R.seeds('E1_benchmark', p)])

    out += ['## Training side: E2 − E1, both over O', '',
            'Between E1 and E2 the training pairs change, and with them the propagation graph and the negative-sampling pool '
            '(Section 3). This effect is never added to the evaluation-side differences above.', '']
    table(out, ['model', 'seed', 'AUC over O', 'Recall@20', 'NDCG@20'],
          [[NAMES[m], s] + [R.cell('training_side', m, s, q, 5, True) for q in ('auc_O', 'recall_O', 'ndcg_O')]
           for m in MODELS for s in R.seeds('training_side', m)])

    path = os.path.join(d, 'summary.md')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(out).rstrip('\n') + '\n')
    print('wrote summary.md: %d lines' % len(out))


if __name__ == '__main__':
    main(sys.argv[1])
