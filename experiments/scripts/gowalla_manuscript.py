"""Put the Gowalla numbers into the manuscript (MEASURED_C_GOWALLA_DESIGN.md Sections 7, 9 and 15).

Every number is looked up in the output folder of analyze_gowalla.py (records.tsv, categories.tsv,
runs.tsv); none is typed. Written on 2026-12-10, before any E1 or E2 output was fetched or opened:
the layout of the tables, the sentence for each possible outcome (manuscript/sections_gowalla_draft)
and the rule that picks it are fixed in advance.

  tables  the body table and the appendix tables, read with the primitive \\input. With 'blank' in
          place of the folder: the same tables with x for every digit.
  fill    copies the draft's .tex files and its tables: \\pend{PATTERN}{TAG} becomes
          \\val{NUMBER}{TAG}, an \\outcome keeps the sentence of the category that the analysis
          found, a \\tally is written out, and \\gwtables becomes the tables' path as seen from
          manuscript/.
  apply   makes the replacements listed in a file such as other_changes.tex, in the manuscript folder
          given. The review copy uses only tables and check. This command changes
          nothing unless every passage is found exactly once.
  check   check_manuscript.py on a main file, with the Gowalla records added to its sources.

Tags beyond those of check_manuscript.py. Gowalla records have the design 'gowalla' and always
need their cluster, 'user' or 'home_cell', as the sixth part of the key:
  cat:ESTIMAND/METRIC/PAIR/SEED/CLUSTER=CATEGORY   number of such rows of categories.tsv; every part
                                                   may be a comma list or use the wildcard *
  catsame:ESTIMAND/METRIC/PAIR/SEED/CLUSTER        number of these rows with the category that the
                                                   pair has in E2_primary, clustered by user; with
                                                   =CATEGORY, only rows of that category count
  opposite:KEY1~KEY2                               number of subjects of KEY1 whose two records have
                                                   opposite signs (KEY2 is read for the same subject)
AUC differences of pairs are printed with the same number of decimals everywhere: 4 as on WN18RR, or
the smallest larger number at which no bound in any of their tables prints as zero. (Changed on
2026-12-11, after the results: the rule fixed in advance looked at the body table only. It gave 4,
which prints a bound of -0.00005 as -0.0001 and several bounds in the appendix as -0.0000.)

The post hoc analysis (analyze_gowalla_local.py; GOWALLA_POSTHOC_20261211.md) is kept apart: its records and
categories are added if ANALYSIS_DIR/../posthoc/analysis exists, and only then is its table written. \\matched
keeps one of three sentences by the rule fixed in that file: 'none' if none of the three pairs with popularity
reverses under either matching, 'all' if all three do under both, and 'mixed' otherwise.

usage: python -I gowalla_manuscript.py tables ANALYSIS_DIR|blank OUT_DIR
       python -I gowalla_manuscript.py fill ANALYSIS_DIR DRAFT_DIR OUT_DIR
       python -I gowalla_manuscript.py apply CHANGES.tex MANUSCRIPT_DIR
       python -I gowalla_manuscript.py check ANALYSIS_DIR MAIN.tex
"""
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_manuscript as CM  # noqa: E402

MODELS = ('popularity', 'mf', 'lgcn2', 'lgcn3')
PAIRS = ('lgcn3-lgcn2', 'lgcn3-mf', 'lgcn3-popularity', 'lgcn2-mf', 'lgcn2-popularity', 'mf-popularity')
NAME = {'popularity': 'popularity', 'mf': 'MF', 'lgcn2': '$K{=}2$', 'lgcn3': '$K{=}3$'}
LONG = {'popularity': 'Popularity', 'mf': 'MF ($K = 0$)', 'lgcn2': 'LightGCN, $K = 2$', 'lgcn3': 'LightGCN, $K = 3$'}
P = 'E2_primary'
MATCHED = ('E2_S1S2', 'E2_S1exact')          # the post hoc estimands
OUTCOME = {'reversal': 'reversal', 'resolved_same_sign': 'same sign', 'no_longer_resolved': 'no longer resolved',
           'newly_resolved': 'newly resolved', 'unresolved_in_both': 'unresolved in both'}
#          one pair, several pairs (the language of design Section 7)
WORDS = {'reversal': ('reverses', 'reverse'),
         'resolved_same_sign': ('stays resolved with the same sign', 'stay resolved with the same sign'),
         'no_longer_resolved': ('is no longer resolved', 'are no longer resolved'),
         'newly_resolved': ('is newly resolved', 'are newly resolved'),
         'unresolved_in_both': ('is unresolved in both', 'are unresolved in both')}
DIFFERENCES = {'delta_O', 'delta_U', 'delta_target', 'delta_U_minus_O', 'c', 'c_bar', 'c_star', 'margin'}


# ---------- sources

def rows(folder, name):
    with open(os.path.join(folder, name), encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def with_posthoc(folder, name):
    """The rows of the main analysis, and those of the post hoc analysis if it is there."""
    extra = os.path.join(folder, '..', 'posthoc', 'analysis')
    return rows(folder, name) + (rows(extra, name) if os.path.exists(os.path.join(extra, name)) else [])


class Sources(CM.Sources):
    """The sources of check_manuscript.py with the Gowalla records and categories."""

    def __init__(self, folder):
        super().__init__()
        self.folder, self._cats = folder, None

    @property
    def records(self):
        if self._records is None:
            CM.Sources.records.fget(self)
            self._records = self._records + with_posthoc(self.folder, 'records.tsv')
        return self._records

    @property
    def cats(self):
        if self._cats is None:
            self._cats = with_posthoc(self.folder, 'categories.tsv')
        return self._cats


def find_cats(key, src):
    parts = key.split('/')
    if len(parts) != 5:
        raise ValueError("a category key needs 5 parts: '%s'" % key)
    hits = [r for r in src.cats if all(CM.match(p, r[k]) for p, k in zip(parts, ('estimand', 'metric', 'pair', 'seed', 'cluster')))]
    if not hits:
        raise ValueError("no category matches '%s'" % key)
    return hits


_evaluate = CM.evaluate


def evaluate(spec, src):
    kind, _, rest = spec.partition(':')
    if kind == 'joint':
        if not hasattr(src, 'joint'):
            parent = os.path.dirname(os.path.abspath(src.folder))
            folder = os.path.join(parent, 'joint_auc')
            if not os.path.isdir(folder):
                folder = os.path.join(CM.P4, 'results', 'joint_auc')
            src.joint = rows(folder, 'intervals.tsv')
            if len(src.joint)!=63 or len({(r['benchmark'],r['pair'],r['quantity']) for r in src.joint})!=63:
                raise ValueError('Expected 63 distinct simultaneous contrasts')
        dataset, *keys = rest.split('/')
        group = [r for r in src.joint if r['benchmark']==dataset]
        shifts = [r for r in group if r['quantity']=='delta_target_minus_delta_O']
        if not shifts:
            raise ValueError('No shifts for ' + dataset)
        if keys == ['pairs']:
            return float(len(shifts))
        if keys == ['changes']:
            return float(sum(int(r['excludes_zero']) for r in shifts))
        if keys == ['family_size']:
            return float(len(group))
        if keys == ['critical_value']:
            return float(shifts[0]['critical_value'])
        pair, quantity, field = keys
        matches = [r for r in group if r['pair']==pair and r['quantity']==quantity]
        if len(matches)!=1 or field not in ('estimate','joint95_lo','joint95_hi'):
            raise ValueError('Bad simultaneous contrast ' + rest)
        return float(matches[0][field])
    if kind == 'tune':
        key, trans = CM.split_trans(rest)
        cluster, scenario, seeds, quantity, field = key.split('/')
        if field not in ('value', 'lo', 'hi'):
            raise ValueError('bad tuning field')
        if not hasattr(src, 'tuning'):
            parent = os.path.dirname(os.path.abspath(src.folder))
            folder = os.path.join(parent, 'tuning', 'analysis')
            if os.path.basename(parent) == 'gw_20261211':
                folder = os.path.join(os.path.dirname(parent), 'gw_tune_20261217', 'output', 'analysis')
            src.tuning = rows(folder, 'records.tsv')
        matches = [r for r in src.tuning if (r['cluster'], r['scenario'], r['seeds'], r['quantity']) ==
                   (cluster, scenario, seeds, quantity)]
        if len(matches) != 1:
            raise ValueError("missing or duplicate tuning estimate: " + key)
        return CM.transform(float(matches[0][field]), trans)
    if kind == 'cat':
        key, _, want = rest.partition('=')
        if want not in OUTCOME:
            raise ValueError("unknown category '%s'" % want)
        return float(sum(r['category'] == want for r in find_cats(key, src)))
    if kind == 'catsame':
        key, _, want = rest.partition('=')
        if want and want not in OUTCOME:
            raise ValueError("unknown category '%s'" % want)
        base = {(r['metric'], r['pair'], r['seed']): r['category'] for r in src.cats
                if r['estimand'] == P and r['cluster'] == 'user'}
        return float(sum(r['category'] == base[(r['metric'], r['pair'], r['seed'])] and want in ('', r['category'])
                         for r in find_cats(key, src)))
    if kind == 'opposite':
        one, two = (k.split('/') for k in rest.split('~'))
        subjects = sorted({r['subject'] for r in src.records if r['design'] == one[0] and r['estimand'] == one[1]
                           and CM.match(one[2], r['subject'])})
        if not subjects:
            raise ValueError("no record matches '%s'" % rest)
        a, b = ([_evaluate('v:' + '/'.join(k[:2] + [s] + k[3:]), src) for s in subjects] for k in (one, two))
        return float(sum(x * y < 0 for x, y in zip(a, b)))
    return _evaluate(spec, src)


CM.evaluate = evaluate          # its check() and its calc: tags look the name up there


# ---------- numbers

class Data:
    """Formatted records. Without a folder every digit is an x."""

    def __init__(self, folder=None):
        self.folder, self.digits, self.posthoc = folder, 4, False
        if folder is None:
            return
        self.r = {(x['estimand'], x['subject'], x['seed'], x['quantity'], x['cluster']):
                  (float(x['value']), float(x['lo']), float(x['hi'])) for x in with_posthoc(folder, 'records.tsv')}
        self.cat = {(x['estimand'], x['metric'], x['pair'], x['seed'], x['cluster']): x['category'] for x in with_posthoc(folder, 'categories.tsv')}
        self.runs = rows(folder, 'runs.tsv')
        self.posthoc = any(k[0] == MATCHED[0] for k in self.r)
        while self.digits < 7 and any(v and not float('%.*f' % (self.digits, v)) for v in self.printed()):
            self.digits += 1

    def printed(self):
        """Every AUC difference of a pair that a table prints, with the bounds of its interval."""
        regions = ('delta_O', 'delta_U', 'delta_target')
        keys = [(est, p, 'mean', q, cl) for p in PAIRS for q in regions for est, cl in
                ((P, 'user'), ('E2_S1', 'user'), ('E2_S2', 'user'), ('E2_S3', 'user'), (P, 'home_cell'))]
        keys += [(est, p, 'mean', q, 'user') for p in PAIRS for est, q in ((P, 'c'), (P, 'margin'), ('E1_benchmark', 'delta_O'))]
        keys += [(P, PAIRS[0], str(s), q, 'user') for s in range(5) for q in regions + ('margin',)]
        if self.posthoc:
            keys += [(est, p, 'mean', q, 'user') for est in MATCHED for p in PAIRS for q in regions]
        return [v for k in keys for v in self.r[k]]

    def get(self, est, subject, seed, q, cluster='user'):
        return self.r[(est, subject, str(seed), q, cluster)]

    def num(self, v, d, signed=False):
        if v is None:
            return ('+' if signed else '') + ('0.' + 'x' * d if d else 'x')
        v += 0.0                                        # no negative zero
        return ('%+.*f' if signed else '%.*f') % (d, v) if d else ('%+d' if signed else '%d') % round(v)

    def triple(self, est, subject, seed, q, cluster='user'):
        return self.get(est, subject, seed, q, cluster) if self.folder else (None,) * 3

    def value(self, est, subject, seed, q, d, signed=False, cluster='user'):
        return self.num(self.triple(est, subject, seed, q, cluster)[0], d, signed)

    def interval(self, est, subject, seed, q, d, signed=False, cluster='user'):
        return '[%s, %s]' % tuple(self.num(v, d, signed) for v in self.triple(est, subject, seed, q, cluster)[1:])

    def span(self, est, subject, q, d, signed=False):
        """Smallest and largest value over the seeds; popularity has one run."""
        seeds = (0,) if subject == 'popularity' else range(5)
        vs = [self.triple(est, subject, s, q)[0] for s in seeds]
        if subject == 'popularity':
            return self.num(vs[0], d, signed)
        lo, hi = (min(vs), max(vs)) if self.folder else (None, None)
        return '%s to %s' % (self.num(lo, d, signed), self.num(hi, d, signed))

    def outcome(self, est, metric, pair, seed='mean', cluster='user'):
        return OUTCOME[self.cat[(est, metric, pair, str(seed), cluster)]] if self.folder else 'outcome'

    def agree(self, est, pair, cluster='user'):
        """How many of the five seeds have the seed mean's outcome."""
        if not self.folder:
            return 'x'
        want = self.cat[(est, 'auc', pair, 'mean', cluster)]
        return str(sum(self.cat[(est, 'auc', pair, str(s), cluster)] == want for s in range(5)))

    def epochs(self, kind, model):
        if not self.folder:
            return 'x to x'
        e = [int(x['best_epoch']) for x in self.runs if x['kind'] == kind and x['model'] == model]
        return '%d to %d' % (min(e), max(e))


# ---------- tables

def pair_name(p):
    return ' $-$ '.join(NAME[m] for m in p.split('-'))


def tex(s):
    """A cell with proper minus signs; those already in math (after $ or {) are left alone."""
    return re.sub(r'(?<![\w${])-(?=[\dx])', '$-$', s)


def tabular(spec, head, body, note):
    """The table, scaled down only if it is wider than its column."""
    out = ['%% generated by scripts/gowalla_manuscript.py; %s' % note,
           r'\setlength{\tabcolsep}{3pt}\setbox0=\hbox{%', r'\begin{tabular}{@{}%s@{}}' % spec, r'\toprule']
    out += [' & '.join(h) + r' \\' for h in head] + [r'\midrule']
    for r in body:
        out.append(r if isinstance(r, str) else ' & '.join(tex(c) for c in r) + r' \\')
    return '\n'.join(out + [r'\bottomrule', r'\end{tabular}}%',
                            r'\leavevmode\ifdim\wd0>\linewidth\resizebox{\linewidth}{!}{\box0}\else\box0\fi']) + '\n'


def spaced(blocks):
    """Blocks of rows with a little space between them."""
    out = []
    for b in blocks:
        out += ([r'\addlinespace[2pt]'] if out else []) + b
    return out


def two_lines(D, label, cells, d, signed=True):
    """A row of values and, below it, their intervals. cells: argument tuples of Data.value, or
    (first line, second line) strings."""
    plain = [isinstance(c[0], str) and len(c) == 2 for c in cells]
    return [[label[0]] + [c[0] if p else D.value(*c[:4], d, signed) for c, p in zip(cells, plain)],
            [label[1]] + [c[1] if p else D.interval(*c[:4], d, signed) for c, p in zip(cells, plain)]]


def table_pairs_body(D):
    d, blocks = D.digits, []
    for p in PAIRS:
        change, star = None, None
        if D.folder:
            star = D.get(P, p, 'mean', 'c_star')[0]
            change = D.get(P, p, 'mean', 'margin')[0] + star          # c sign(delta_O)
        blocks.append(two_lines(D, (pair_name(p), r'\quad\emph{%s}' % D.outcome(P, 'auc', p)),
                                [(P, p, 'mean', 'delta_O'), (P, p, 'mean', 'delta_target'),
                                 (D.num(change, d, True), '(%s)' % D.num(star, d))], d))
    return tabular('lrrr', [['Pair', r'$\Delta_O$', r'$\Delta_{\mathrm{target}}$', r'$c\,\mathrm{sign}(\Delta_O)$'],
                            ['', '', '', r'($c^*$)']], spaced(blocks), 'E2_primary, seed means, cluster user')


def table_pairs(D):
    d, blocks = D.digits, []
    for p in PAIRS:
        star, cov = ((D.get(P, p, 'mean', q)[0] for q in ('c_star', 'cov_W_c')) if D.folder else (None, None))
        small = '(0.0x)' if cov is None else ('(%.1e)' % cov).replace('e-0', 'e-')
        small = re.sub(r'\((-?[\d.]+)e(-?\d+)\)', r'($\1{\\times}10^{\2}$)', small)
        blocks.append(two_lines(D, (pair_name(p), r'\quad\emph{%s}' % D.outcome(P, 'auc', p)),
                                [(P, p, 'mean', q) for q in ('delta_O', 'delta_U', 'delta_target', 'c', 'margin')]
                                + [(D.num(star, d), small)], d))
    return tabular('lrrrrrr', [['Pair', r'$\Delta_O$', r'$\Delta_U$', r'$\Delta_{\mathrm{target}}$', '$c$', 'Margin', '$c^*$'],
                               [''] * 6 + [r'(Cov)']], spaced(blocks), 'E2_primary, seed means, cluster user')


def table_models_auc(D):
    body = [[LONG[m]] + ['%s %s' % (D.value(est, m, 'mean', q, 4, s), D.interval(est, m, 'mean', q, 4, s))
                         for est, q, s in ((P, 'auc_O', False), (P, 'auc_U', False), (P, 'auc_U_minus_O', True),
                                           ('E2_S2', 'auc_U_minus_O', True))] for m in MODELS]
    return tabular('lrrrr', [['Model', 'AUC($O$)', 'AUC($U$)', 'AUC($U$) $-$ AUC($O$)', 'the same under S2']], body,
                   'E2_primary and E2_S2, seed means, cluster user')


def table_models_top20(D):
    blocks = []
    for m in MODELS:
        first, second = [LONG[m]], ['']
        for q, d, s in (('recall_O', 4, False), ('recall_C_minus_O', 4, True), ('ndcg_O', 4, False), ('ndcg_C_minus_O', 4, True),
                        ('any_u_in_top20', 3, False), ('top20_dropped', 3, False)):
            first.append(D.value(P, m, 'mean', q, d, s))
            second.append(D.interval(P, m, 'mean', q, d, s))
        blocks.append([first, second])
    return tabular('lrrrrrr', [['', 'Recall@20', 'Recall@20', 'NDCG@20', 'NDCG@20', 'Users with', 'Top-20 hits'],
                               ['Model', 'on $O$', 'target $-$ $O$', 'on $O$', 'target $-$ $O$', '$U$ in top 20', 'displaced']],
                   spaced(blocks), 'E2_primary, seed means, cluster user')


def table_pairs_top20(D):
    body = []
    for p in PAIRS:
        r = [pair_name(p)]
        for m in ('recall', 'ndcg'):
            r += ['%s %s' % (D.value(P, p, 'mean', 'delta_%s_%s' % (m, x), 4, True), D.interval(P, p, 'mean', 'delta_%s_%s' % (m, x), 4, True))
                  for x in 'OC'] + [r'\emph{%s}' % D.outcome(P, m, p)]
        body.append(r)
    blocks = []
    for r in body:                                      # two lines per pair: Recall@20, then NDCG@20
        blocks.append([[r[0], 'Recall@20'] + r[1:4], ['', 'NDCG@20'] + r[4:7]])
    return tabular('llrrl', [['Pair', 'Metric', 'On $O$', 'On the target', 'Outcome']], spaced(blocks),
                   'E2_primary, seed means, cluster user')


def table_sensitivity(D):
    blocks = []
    for p in PAIRS:
        rows_ = []
        for label, est, cl in (('primary', P, 'user'), ('S1, local candidates', 'E2_S1', 'user'), ('S2, shared degree bins', 'E2_S2', 'user'),
                               ('S3, co-located removed', 'E2_S3', 'user'), ('primary, home cells', P, 'home_cell')):
            rows_.append([pair_name(p) if label == 'primary' else '', label]
                         + ['%s %s' % (D.value(est, p, 'mean', q, D.digits, True, cl), D.interval(est, p, 'mean', q, D.digits, True, cl))
                            for q in ('delta_O', 'delta_U', 'delta_target')]
                         + [r'\emph{%s}' % D.outcome(est, 'auc', p, 'mean', cl), D.agree(est, p, cl)])
        blocks.append(rows_)
    return tabular('llrrrlr', [['Pair', 'Estimand', r'$\Delta_O$', r'$\Delta_U$', r'$\Delta_{\mathrm{target}}$', 'Outcome', 'Seeds']],
                   spaced(blocks), 'seed means')


def table_posthoc(D):
    blocks = []
    for p in PAIRS:
        blocks.append([[pair_name(p) if est == 'E2_S1' else '', label]
                       + ['%s %s' % (D.value(est, p, 'mean', q, D.digits, True), D.interval(est, p, 'mean', q, D.digits, True))
                          for q in ('delta_O', 'delta_U', 'delta_target')]
                       + [r'\emph{%s}' % D.outcome(est, 'auc', p), D.agree(est, p)]
                       for label, est in (('S1', 'E2_S1'), ("S1, S2's degree bins", MATCHED[0]), ('S1, equal degree', MATCHED[1]))])
    return tabular('llrrrlr', [['Pair', 'Candidates', r'$\Delta_O$', r'$\Delta_U$', r'$\Delta_{\mathrm{target}}$', 'Outcome', 'Seeds']],
                   spaced(blocks), 'post hoc, seed means, cluster user')


def table_seeds(D):
    p, body = PAIRS[0], []
    for s in (0, 1, 2, 3, 4, 'mean'):
        body += ([r'\midrule'] if s == 'mean' else []) + [
            [str(s)] + ['%s %s' % (D.value(P, p, s, q, D.digits, True), D.interval(P, p, s, q, D.digits, True))
                        for q in ('delta_O', 'delta_U', 'delta_target', 'margin')] + [r'\emph{%s}' % D.outcome(P, 'auc', p, s)]]
    return tabular('lrrrrl', [['Seed', r'$\Delta_O$', r'$\Delta_U$', r'$\Delta_{\mathrm{target}}$', 'Margin', 'Outcome']], body,
                   'E2_primary, lgcn3-lgcn2, cluster user')


def table_e1_pairs(D):
    body = [[pair_name(p)] + ['%s %s' % (D.value('E1_benchmark', p, 'mean', q, d, True), D.interval('E1_benchmark', p, 'mean', q, d, True))
                              for q, d in (('delta_O', D.digits), ('delta_recall_O', 4), ('delta_ndcg_O', 4))] for p in PAIRS]
    return tabular('lrrr', [['Pair', 'AUC', 'Recall@20', 'NDCG@20']], body, 'E1_benchmark, seed means, cluster user')


def table_training(D):
    body = []
    for m in MODELS:
        e = ['---', '---'] if m == 'popularity' else [D.epochs('E1', m), D.epochs('E2', m)]
        body.append([LONG[m]] + [D.span('E1_benchmark', m, q, 4) for q in ('auc_O', 'recall_O', 'ndcg_O')]
                    + [D.span('training_side', m, q, 4, True) for q in ('auc_O', 'recall_O', 'ndcg_O')] + e)
    return tabular('lrrrrrrrr', [['', r'\multicolumn{3}{c}{E1, on $O$}', r'\multicolumn{3}{c}{E2 $-$ E1, on $O$}', r'\multicolumn{2}{c}{Best epoch}'],
                                 ['Model', 'AUC', 'Recall@20', 'NDCG@20', 'AUC', 'Recall@20', 'NDCG@20', 'E1', 'E2']], body,
                   'smallest and largest value over the seeds')


TABLES = {'pairs_body': table_pairs_body, 'pairs': table_pairs, 'models_auc': table_models_auc, 'models_top20': table_models_top20,
          'pairs_top20': table_pairs_top20, 'sensitivity': table_sensitivity, 'seeds': table_seeds, 'e1_pairs': table_e1_pairs,
          'training': table_training}


def write_tables(D, out):
    os.makedirs(out, exist_ok=True)
    tables = dict(TABLES, **({'posthoc': table_posthoc} if D.posthoc else {}))
    for name, f in tables.items():
        with open(os.path.join(out, name + '.tex'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(f(D))
    print('%d tables in %s; AUC differences with %d decimals' % (len(tables), out, D.digits))


# ---------- text

def argument(text, i):
    """The brace group that starts at or after i (white space and comments skipped): content, end."""
    i = re.compile(r'(?:\s|%[^\n]*\n)*').match(text, i).end()
    if text[i:i + 1] != '{':
        raise ValueError('a brace group is missing near: %r' % text[i:i + 40])
    depth, j = 0, i
    while True:
        c = text[j]
        if c == '\\':
            j += 1
        elif c == '%':
            j = text.index('\n', j)
        else:
            depth += (c == '{') - (c == '}')
            if depth == 0:
                return text[i + 1:j], j + 1
        j += 1


def overall(src):
    """One word for the six pairs: a reversal counts first, then a lost and a gained resolution."""
    found = {r['category'] for r in find_cats(P + '/auc/*-*/mean/user', src)}
    return next(c for c in ('reversal', 'no_longer_resolved', 'newly_resolved', 'unresolved_in_both', 'resolved_same_sign') if c in found)


def pick_outcomes(text, src):
    while True:
        m = re.search(r'\\outcome(?![a-zA-Z])', text)
        if not m:
            return text
        key, i = argument(text, m.end())
        block, end = argument(text, i)
        if key == 'overall':
            want = overall(src)
        else:
            hit = find_cats(key, src)
            if len(hit) != 1:
                raise ValueError("'%s' matches %d categories" % (key, len(hit)))
            want = hit[0]['category']
        options, j = {}, 0
        while True:
            w = re.compile(r'(?:\s|%[^\n]*\n)*\\when').match(block, j)
            if not w:
                break
            name, j = argument(block, w.end())
            options[name], j = argument(block, j)
        if set(options) != set(OUTCOME):
            raise ValueError("%s: the sentences do not cover the five categories: %s" % (key, sorted(options)))
        text = text[:m.start()] + options[want].strip() + text[end:]


def pick_matched(text, src):
    while True:
        m = re.search(r'\\matched(?![a-zA-Z])', text)
        if not m:
            return text
        block, end = argument(text, m.end())
        n = [sum(r['category'] == 'reversal' for r in find_cats(e + '/auc/*-popularity/mean/user', src)) for e in MATCHED]
        want = 'none' if n == [0, 0] else 'all' if n == [3, 3] else 'mixed'
        options, j = {}, 0
        while True:
            w = re.compile(r'(?:\s|%[^\n]*\n)*\\when').match(block, j)
            if not w:
                break
            name, j = argument(block, w.end())
            options[name], j = argument(block, j)
        if set(options) != {'none', 'all', 'mixed'}:
            raise ValueError('\\matched: the sentences do not cover the three cases: %s' % sorted(options))
        text = text[:m.start()] + options[want].strip() + text[end:]


def tally(key, src):
    n = {c: sum(r['category'] == c for r in find_cats(key, src)) for c in WORDS}
    total = sum(n.values())
    said = [r'%s\val{%d}{cat:%s=%s} %s' % ('all ' if k == total else '', k, key, c, WORDS[c][k > 1]) for c, k in n.items() if k]
    if not n['reversal']:
        said = ['none reverses'] + said
    return said[0] if len(said) == 1 else ', '.join(said[:-1]) + ' and ' + said[-1]


def write_number(pattern, tag, digits, src):
    """The value of a tag in the form of its pattern: '+' for a signed number, one x per decimal."""
    m = re.fullmatch(r'(\+?)(x+|0\.(x+)|x+\.(x+))', pattern)
    if not m:
        raise ValueError("cannot read the pattern '%s'" % pattern)
    d = len(m.group(3) or m.group(4) or '')
    if d == 4 and re.search(r'gowalla/E[12]_', tag) and any('/%s/' % q in tag or '/%s.' % q in tag for q in DIFFERENCES):
        d = digits
    v = evaluate(tag, src) + 0.0                        # no negative zero
    return ('%+.*f' if m.group(1) else '%.*f') % (d, v)


def fill_text(text, src, digits):
    text = re.sub(r'\\tally\{([^{}]*)\}', lambda m: tally(m.group(1), src), pick_matched(pick_outcomes(text, src), src))
    return re.sub(r'\\pend\{([^{}]*)\}\{((?:[^{}]|\{[^{}]*\})*)\}',
                  lambda m: r'\val{%s}{%s}' % (write_number(m.group(1), m.group(2), digits, src), m.group(2)), text)


def fill(folder, draft, out):
    D, src, tables = Data(folder), Sources(folder), os.path.join(out, 'tables')
    write_tables(D, tables)
    seen = os.path.relpath(tables, os.path.join(CM.P4, 'manuscript')).replace(os.sep, '/')
    for name in sorted(os.listdir(draft)):
        if name == 'posthoc.tex' and not D.posthoc:
            print('not filled: %s (no post hoc analysis next to %s)' % (name, folder))
        elif name.endswith('.tex') and name != 'draft_macros.tex':
            with open(os.path.join(draft, name), encoding='utf-8') as f:
                text = fill_text(f.read(), src, D.digits).replace(r'\gwtables', seen)
            left = re.findall(r'\\(?:pend|outcome|matched|when|tally)(?![a-zA-Z])', text)
            if left:
                raise SystemExit('%s: %d placeholders left' % (name, len(left)))
            with open(os.path.join(out, name), 'w', encoding='utf-8', newline='\n') as f:
                f.write(text)
            print('filled', name)
    print('overall outcome of the six pairs:', overall(src))


def apply(changes, folder):
    blocks, texts = [], {}
    with open(changes, encoding='utf-8') as f:
        for line in f:
            key, _, value = line[3:].strip().partition(' ') if line.startswith('%@ ') else ('', '', '')
            if key == 'FILE':
                blocks.append({'FILE': value, 'new': ''})
            elif key in ('FROM', 'TO'):
                blocks[-1][key] = r'\s+'.join(re.escape(w) for w in value.split())
            elif key:
                raise SystemExit("unknown line '%s'" % line.strip())
            elif blocks:
                blocks[-1]['new'] += line
    for b in blocks:
        path = os.path.join(folder, *b['FILE'].split('/'))
        if path not in texts:
            with open(path, encoding='utf-8', newline='') as f:
                texts[path] = f.read()
        hits = list(re.finditer(b['FROM'] + (r'[\s\S]*?' + b['TO'] if 'TO' in b else ''), texts[path]))
        if len(hits) != 1:
            raise SystemExit('%s: a passage occurs %d times: %s' % (b['FILE'], len(hits), b['FROM']))
        texts[path] = texts[path][:hits[0].start()] + b['new'].rstrip('\n') + texts[path][hits[0].end():]
    for path, text in texts.items():
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
    print('%d replacements in %d files of %s' % (len(blocks), len(texts), folder))


def check(folder, main):
    n, fails, sourced, warn = CM.check(CM.latex_to_tagged(main), Sources(folder))
    print('%d tagged numbers checked: %d pass, %d fail' % (n, n - len(fails), len(fails)))
    for x in fails:
        print('  FAIL', x)
    print('%d numbers to check by hand, %d untagged' % (len(sourced), len(warn)))
    for x in warn:
        print('  ', x)
    return 1 if fails else 0


def run(argv):
    if len(argv) == 3 and argv[0] == 'tables':
        write_tables(Data(None if argv[1] == 'blank' else argv[1]), argv[2])
    elif len(argv) == 4 and argv[0] == 'fill':
        fill(*argv[1:])
    elif len(argv) == 3 and argv[0] == 'apply':
        apply(*argv[1:])
    elif len(argv) == 3 and argv[0] == 'check':
        return check(*argv[1:])
    else:
        raise SystemExit(__doc__[__doc__.index('usage'):])
    return 0


if __name__ == '__main__':
    sys.exit(run(sys.argv[1:]))
