"""Tables and counts for the paper from the study of six models (GOWALLA_EXPANSION_DESIGN.md, Sections 6 and 7).

python -B -P -X utf8 gowalla_expansion/added/paper_more.py FETCH_DIR TABLE_DIR        (from experiments)
  FETCH_DIR   gowalla_expansion/stored: analysis/ as written on the cluster, fetch/accounting.txt from sacct
  TABLE_DIR   manuscript/tables_gowalla6
Writes the tables and gowalla_expansion/added/paper_numbers.json. No number is typed. The table style and the formatting of the
earlier study are imported from scripts/gowalla_manuscript.py, which stays as it is.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P4 = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(P4, 'scripts'))
import gowalla_manuscript as GM  # noqa: E402

P, NEAR, BINS, EQUAL = 'E2_primary', 'E2_S1', 'E2_S1S2', 'E2_S1exact'
MODELS = ('popularity', 'mf', 'lgcn2', 'lgcn3', 'simplex', 'bspm')
OLD = GM.PAIRS
NEW = ('simplex-lgcn3', 'simplex-lgcn2', 'simplex-mf', 'simplex-popularity', 'bspm-simplex', 'bspm-lgcn3', 'bspm-lgcn2', 'bspm-mf', 'bspm-popularity')
ALL = OLD + NEW
SINGLE = ('popularity', 'bspm')                 # one run each
GM.NAME.update(simplex='SimpleX', bspm='BSPM-EM')
GM.LONG.update(simplex='SimpleX', bspm='BSPM-EM')
GM.PAIRS = NEW                                  # the imported tables loop over these


class Data(GM.Data):
    def agree(self, est, pair, cluster='user'):
        if all(m in SINGLE for m in pair.split('-')):
            return '---'
        return super().agree(est, pair, cluster)

    def span(self, est, subject, q, d, signed=False):
        if subject in SINGLE:
            return self.num(self.triple(est, subject, 0, q)[0], d, signed)
        return super().span(est, subject, q, d, signed)


def table_models(D):
    cells = (('auc_O', 4), ('auc_U', 4), ('auc_C', 4), ('recall_O', 4), ('recall_C', 4), ('ndcg_O', 4), ('ndcg_C', 4), ('u_in_top20', 2))
    blocks = [[[GM.LONG[m]] + [D.value(P, m, 'mean', q, d) for q, d in cells], [''] + [D.interval(P, m, 'mean', q, d) for q, d in cells]] for m in MODELS]
    return GM.tabular('lrrrrrrrr', [['', r'\multicolumn{3}{c}{AUC}', r'\multicolumn{2}{c}{Recall@20}', r'\multicolumn{2}{c}{NDCG@20}', '$U$ in'],
                                    ['Model', '$O$', '$U$', 'target', '$O$', 'target', '$O$', 'target', 'top 20']], GM.spaced(blocks),
                      'E2_primary, seed means, cluster user')


def table_counts(D, N):
    label = {(P, 'auc'): 'AUC, full target', ('E2_S2', 'auc'): 'AUC, S2, matched degree', ('E2_S3', 'auc'): 'AUC, S3, co-located removed',
             (NEAR, 'auc'): 'AUC, S1, near the user', (BINS, 'auc'): "AUC, S1 in S2's degree bins", (EQUAL, 'auc'): 'AUC, S1 at equal degree',
             (P, 'recall'): 'Recall@20, full target', (P, 'ndcg'): 'NDCG@20, full target'}
    body = []
    for (est, metric), name in label.items():
        c = N['outcomes'][est + '_' + metric]
        body.append([name] + ['%d (%d)' % (c['all'][k], c['new'][k]) for k in ('same_sign', 'reversal', 'no_longer_resolved', 'smaller')])
    return GM.tabular('lrrrr', [['', 'Same', '', 'No longer', 'Smaller on'], ['Comparison', 'sign', 'Reversal', 'resolved', 'the target']], body,
                      'seed means, cluster user; in brackets the nine new pairs')


def table_sensitivity(D):
    blocks = []
    for p in NEW:
        rows = []
        for label, est, cl in (('primary, home cells', P, 'home_cell'), ('S1, near the user', NEAR, 'user'), ("S1, S2's degree bins", BINS, 'user'),
                               ('S1, equal degree', EQUAL, 'user'), ('S2, matched degree', 'E2_S2', 'user'), ('S3, co-located removed', 'E2_S3', 'user')):
            rows.append([GM.pair_name(p) if not rows else '', label]
                        + ['%s %s' % (D.value(est, p, 'mean', q, D.digits, True, cl), D.interval(est, p, 'mean', q, D.digits, True, cl)) for q in ('delta_O', 'delta_U', 'delta_target')]
                        + [r'\emph{%s}' % D.outcome(est, 'auc', p, 'mean', cl), D.agree(est, p, cl)])
        blocks.append(rows)
    return GM.tabular('llrrrlr', [['Pair', 'Candidates', r'$\Delta_O$', r'$\Delta_U$', r'$\Delta_{\mathrm{target}}$', 'Outcome', 'Seeds']], GM.spaced(blocks), 'seed means')


LABEL = {(P, 'auc'): 'AUC, full target', ('E2_S2', 'auc'): 'AUC, S2', ('E2_S3', 'auc'): 'AUC, S3', (NEAR, 'auc'): 'AUC, S1', (BINS, 'auc'): "AUC, S1 in S2's bins",
         (EQUAL, 'auc'): 'AUC, S1 at equal degree', (P, 'recall'): 'Recall@20', (P, 'ndcg'): 'NDCG@20'}


def exceptions(D):
    """Outcomes of the seed mean that fewer than four of five seeds share, or that change when home cells are resampled (Section 7, rule 5)."""
    out = []
    for est, metric in LABEL:
        for p in ALL:
            mean, home = (D.cat[(est, metric, p, 'mean', cl)] for cl in ('user', 'home_cell'))
            single = all(m in SINGLE for m in p.split('-'))
            seeds = None if single else sum(D.cat[(est, metric, p, str(k), 'user')] == mean for k in range(5))
            if mean != home or (seeds is not None and seeds < 4):
                out.append((est, metric, p, mean, home, seeds))
    return out


def table_exceptions(D):
    blocks, last = [], None
    for est, metric, p, mean, home, seeds in exceptions(D):
        if (est, metric) != last:
            blocks.append([])
        blocks[-1].append([LABEL[est, metric] if (est, metric) != last else '', GM.pair_name(p), GM.OUTCOME[mean], GM.OUTCOME[home], '---' if seeds is None else str(seeds)])
        last = est, metric
    return GM.tabular('llllr', [['Comparison', 'Pair', 'Seed mean, users resampled', 'Seed mean, home cells resampled', 'Seeds']], GM.spaced(blocks),
                      'outcomes that depend on the seed or on the clustering')


def table_joint(J):
    cell = lambda p, q: '$[%+.3f, %+.3f]$' % tuple(1000 * float(J[(p, q)]['joint95_' + e]) for e in ('lo', 'hi'))
    rows = [[GM.pair_name(p)] + [cell(p, q) for q in ('delta_O', 'delta_target', 'delta_target_minus_delta_O')] for p in ALL]
    return GM.tabular('lrrr', [['Pair', r'$\Delta_O$', r'$\Delta_{\mathrm{target}}$', r'$\Delta_{\mathrm{target}}-\Delta_O$']],
                      [' & '.join(r) + r' \\' for r in rows], 'joint.tsv, thousandths of AUC')


def numbers(D, J, accounting):
    out = {'pairs': len(ALL), 'new_pairs': len(NEW), 'outcomes': {}}
    q = {'auc': ('delta_O', 'delta_target'), 'recall': ('delta_recall_O', 'delta_recall_C'), 'ndcg': ('delta_ndcg_O', 'delta_ndcg_C')}
    kinds = {'same_sign': 'resolved_same_sign', 'reversal': 'reversal', 'no_longer_resolved': 'no_longer_resolved', 'newly_resolved': 'newly_resolved', 'unresolved_in_both': 'unresolved_in_both'}
    g = lambda est, p, quantity, seed='mean': D.get(est, p, seed, quantity)[0]
    for est, metric in ((P, 'auc'), ('E2_S2', 'auc'), ('E2_S3', 'auc'), (NEAR, 'auc'), (BINS, 'auc'), (EQUAL, 'auc'), (P, 'recall'), (P, 'ndcg')):
        o, t = q[metric]
        out['outcomes'][est + '_' + metric] = {
            group: dict({k: sum(D.cat[(est, metric, p, 'mean', 'user')] == v for p in pairs) for k, v in kinds.items()},
                        smaller=sum(abs(g(est, p, t)) < abs(g(est, p, o)) for p in pairs))
            for group, pairs in (('all', ALL), ('new', NEW))}
    same = [p for p in ALL if D.cat[(P, 'auc', p, 'mean', 'user')] == 'resolved_same_sign']
    ratio = {p: g(P, p, 'delta_target') / g(P, p, 'delta_O') for p in same}
    near = [p for p in ALL if D.cat[(NEAR, 'auc', p, 'mean', 'user')] == 'reversal']
    out['auc'] = {'same_sign_and_smaller': sum(abs(r) < 1 for r in ratio.values()), 'same_sign_ratio_min': min(ratio.values()),
                  'same_sign_ratio_max_below_one': max(r for r in ratio.values() if r < 1), 'grows': [p for p, r in ratio.items() if r > 1],
                  'reversed': [p for p in ALL if p not in same], 'best_on_O': max(MODELS, key=lambda m: g(P, m, 'auc_O')), 'best_on_target': max(MODELS, key=lambda m: g(P, m, 'auc_C')),
                  'fewest_seeds_that_share_a_reversal': min(int(D.agree(P, p)) for p in ALL if p not in same and D.agree(P, p) != '---'),
                  'reversals_with_home_cells': sum(D.cat[(P, 'auc', p, 'mean', 'home_cell')] == 'reversal' for p in ALL),
                  'S3_same_outcome': sum(D.cat[('E2_S3', 'auc', p, 'mean', 'user')] == D.cat[(P, 'auc', p, 'mean', 'user')] for p in ALL)}
    out['near'] = {'reversed': near, 'still_reversed_in_bins': sum(D.cat[(BINS, 'auc', p, 'mean', 'user')] == 'reversal' for p in near),
                   'still_reversed_at_equal_degree': sum(D.cat[(EQUAL, 'auc', p, 'mean', 'user')] == 'reversal' for p in near),
                   'fewest_seeds': min(int(D.agree(NEAR, p)) for p in near if D.agree(NEAR, p) != '---')}
    for metric in ('recall', 'ndcg'):
        change = {'wider': [], 'narrower': [], 'unresolved': []}
        for p in ALL:
            o, (d, lo, hi) = g(P, p, 'delta_%s_O' % metric), D.get(P, p, 'mean', 'delta_%s_C_minus_O' % metric)
            change['unresolved' if lo <= 0 <= hi else 'wider' if o * d > 0 else 'narrower'].append(p)
        out[metric] = {k: len(v) for k, v in change.items()}
        out[metric]['reversed'] = [p for p in ALL if D.cat[(P, metric, p, 'mean', 'user')] == 'reversal']
        out[metric]['wider_pairs'] = change['wider']
        out[metric]['narrower_same_sign'] = len([p for p in change['narrower'] if p not in out[metric]['reversed']])
    X = exceptions(D)
    out['exceptions'] = {'all': len(X), 'fewer_than_four_seeds': sum(x[5] is not None and x[5] < 4 for x in X), 'home_cells': sum(x[3] != x[4] for x in X), 'outcomes': len(LABEL) * len(ALL),
                         'a_reversal_against_the_same_sign': sum({x[3], x[4]} == {'reversal', 'resolved_same_sign'} for x in X)}
    opposite = lambda a, b: sum(g(P, p, a) * g(P, p, b) < 0 for p in ALL)
    out['auc_against_recall'] = {'opposite_on_O': opposite('delta_O', 'delta_recall_O'), 'opposite_on_target': opposite('delta_target', 'delta_recall_C')}
    order = lambda est, quantity: sorted(MODELS, key=lambda m: -g(est, m, quantity))
    out['order'] = {'E1_auc_O': order('E1_benchmark', 'auc_O'), 'E2_auc_O': order(P, 'auc_O'), 'E2_auc_target': order(P, 'auc_C'),
                    'E1_recall_O': order('E1_benchmark', 'recall_O'), 'E2_recall_O': order(P, 'recall_O'), 'E2_recall_target': order(P, 'recall_C')}
    excl = lambda p, k: float(J[(p, k)]['joint95_lo']) > 0 or float(J[(p, k)]['joint95_hi']) < 0
    est_ = lambda p, k: float(J[(p, k)]['estimate'])
    first = next(iter(J.values()))
    out['joint'] = {'contrasts': len(J), 'family_size': int(first['family_size']), 'critical_value': float(first['critical_value']),
                    'changes': sum(excl(p, 'delta_target_minus_delta_O') for p in ALL),
                    'reversals': sum(excl(p, 'delta_O') and excl(p, 'delta_target') and est_(p, 'delta_O') * est_(p, 'delta_target') < 0 for p in ALL),
                    'unresolved': ['%s/%s' % k for k in J if not excl(*k)]}
    seconds = {'E1': 0, 'E2': 0, 'reproduction': 0, 'checks': 0}
    for line in open(accounting, encoding='utf8'):
        job, name, state, elapsed, tres, _ = line.rstrip('\n').split('|')
        if not name.startswith('gm_') or 'gres/gpu=1' not in tres:
            continue
        task = int(job.split('_')[1]) if '_' in job else None
        kind = {'gm_speed': 'checks', 'gm_gate': 'reproduction', 'gm_runs': 'E1' if task is not None and task < 6 else 'E2'}[name]
        seconds[kind] += int(elapsed)
    out['gpu'] = {k: {'hours': v / 3600} for k, v in seconds.items()}
    out['gpu']['E1']['runs'] = out['gpu']['E2']['runs'] = 6
    out['gpu']['reproduction']['runs'] = out['gpu']['checks']['runs'] = 2
    out['gpu']['total'] = {'runs': 16, 'hours': sum(seconds.values()) / 3600}
    return out


def main():
    fetch, tables = sys.argv[1:3]
    D = Data(os.path.join(fetch, 'analysis'))
    assert D.digits <= 5
    D.digits = 5                                 # as in the tables of the earlier study
    J = {(r['pair'], r['quantity']): r for r in GM.rows(os.path.join(fetch, 'analysis'), 'joint.tsv')}
    assert set(J) == {(p, k) for p in ALL for k in ('delta_O', 'delta_target', 'delta_target_minus_delta_O')}
    N = numbers(D, J, os.path.join(fetch, 'fetch', 'accounting.txt'))
    os.makedirs(tables, exist_ok=True)
    for name, text in {'models': table_models(D), 'counts': table_counts(D, N), 'pairs': GM.table_pairs(D), 'sensitivity': table_sensitivity(D),
                       'pairs_top20': GM.table_pairs_top20(D), 'e1_pairs': GM.table_e1_pairs(D), 'joint': table_joint(J), 'exceptions': table_exceptions(D)}.items():
        with open(os.path.join(tables, name + '.tex'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(text.replace('generated by scripts/gowalla_manuscript.py', 'generated by gowalla_expansion/added/paper_more.py'))
    with open(os.path.join(HERE, 'paper_numbers.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(N, f, indent=1)
        f.write('\n')
    print('AUC differences with %d decimals' % D.digits)
    print(json.dumps(N, indent=1))


main()
