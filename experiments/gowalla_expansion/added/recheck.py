"""Read the fetched records of the six models again, with nothing but csv, and check what the paper will say about them.

python -I -B recheck.py ANALYSIS_DIR EARLIER_DIR
Every pair difference is recomputed from the records of the single models and seeds, every outcome from its two intervals.
"""
import csv
import sys
from collections import Counter, defaultdict

new, old = sys.argv[1], sys.argv[2]
rows = lambda p: list(csv.DictReader(open(p, encoding='utf8', newline=''), delimiter='\t'))
R = {(r['estimand'], r['subject'], r['seed'], r['quantity'], r['cluster']): (float(r['value']), float(r['lo']), float(r['hi'])) for r in rows(new + '/records.tsv')}
CAT = {(r['estimand'], r['metric'], r['pair'], r['seed'], r['cluster']): r['category'] for r in rows(new + '/categories.tsv')}
MODELS = ('popularity', 'mf', 'lgcn2', 'lgcn3', 'simplex', 'bspm')
PAIRS = sorted({k[2] for k in CAT})
SINGLE = {'popularity', 'bspm'}
assert len(PAIRS) == 15
bad = []
def close(a, b, what, tol=1e-9):
    if abs(a - b) > tol: bad.append((what, a, b))
# 1. every pair is the difference of its two models, seed by seed, and the seed mean is their mean
n = 0
for est in ('E1_benchmark', 'E2_primary', 'E2_S1', 'E2_S2', 'E2_S3', 'E2_S1S2', 'E2_S1exact'):
    for p in PAIRS:
        a, b = p.split('-')
        single = a in SINGLE and b in SINGLE
        for dq, mq in (('delta_O', 'auc_O'), ('delta_U', 'auc_U'), ('delta_recall_O', 'recall_O'), ('delta_ndcg_O', 'ndcg_O')):
            vals = []
            for s in ('0',) if single else '01234':
                x, y, z = R.get((est, a, '0' if a in SINGLE else s, mq, 'user')), R.get((est, b, '0' if b in SINGLE else s, mq, 'user')), R.get((est, p, s, dq, 'user'))
                if None in (x, y, z): continue
                close(x[0] - y[0], z[0], (est, p, s, dq)); vals.append(z[0]); n += 1
            m = R.get((est, p, 'mean', dq, 'user'))
            if vals and m: close(sum(vals) / len(vals), m[0], (est, p, 'mean', dq)); n += 1
print('pair differences recomputed:', n, ' wrong:', len(bad))
# 2. the target value is the mixture of O and U with weight W (W hardly varies over users)
W = R[('E2_primary', 'coverage', 'all', 'W', 'user')][0]
worst = max(abs(R[('E2_primary', p, 'mean', 'delta_target', 'user')][0] - (1 - W) * R[('E2_primary', p, 'mean', 'delta_O', 'user')][0] - W * R[('E2_primary', p, 'mean', 'delta_U', 'user')][0]) for p in PAIRS)
print('mixture identity, largest residual over 15 pairs: %.1e' % worst)
# 3. every outcome from its two intervals
def outcome(o, t):
    so, st = (0 if v[1] <= 0 <= v[2] else (1 if v[0] > 0 else -1) for v in (o, t))
    return 'unresolved_in_both' if not so and not st else 'no_longer_resolved' if so and not st else 'newly_resolved' if st and not so else 'reversal' if so != st else 'resolved_same_sign'
wrong = checked = 0
for (est, metric, p, s, cl), c in CAT.items():
    q = {'auc': ('delta_O', 'delta_target')}.get(metric, ('delta_%s_O' % metric, 'delta_%s_C' % metric))
    o, t = R.get((est, p, s, q[0], cl)), R.get((est, p, s, q[1], cl))
    if o is None or t is None: continue
    checked += 1; wrong += outcome(o, t) != c
print('outcomes recomputed: %d of %d, wrong: %d' % (checked, len(CAT), wrong))
# 4. the earlier study, value by value
E = {}
for folder in (old + '/analysis', old + '/posthoc/analysis'):
    for r in rows(folder + '/records.tsv'): E[(r['estimand'], r['subject'], r['seed'], r['quantity'], r['cluster'])] = (float(r['value']), float(r['lo']), float(r['hi']))
both = [k for k in E if k in R]
print('earlier records: %d, found again: %d, largest difference %.1e' % (len(E), len(both), max(max(abs(x - y) for x, y in zip(E[k], R[k])) for k in both)))
# 5. what the paper needs
for metric, q in (('auc', ('delta_O', 'delta_target')), ('recall', ('delta_recall_O', 'delta_recall_C')), ('ndcg', ('delta_ndcg_O', 'delta_ndcg_C'))):
    rev = [p for p in PAIRS if CAT[('E2_primary', metric, p, 'mean', 'user')] == 'reversal']
    small = [p for p in PAIRS if abs(R[('E2_primary', p, 'mean', q[1], 'user')][0]) < abs(R[('E2_primary', p, 'mean', q[0], 'user')][0])]
    print(metric, Counter(CAT[('E2_primary', metric, p, 'mean', 'user')] for p in PAIRS), 'reversal:', rev, '| smaller on the target:', len(small), 'not:', [p for p in PAIRS if p not in small])
for q in ('auc_O', 'auc_target', 'recall_O', 'recall_C', 'ndcg_O', 'ndcg_C'):
    v = {m: R.get(('E2_primary', m, 'mean', q, 'user')) for m in MODELS}
    if all(v.values()): print('%-11s' % q, ' > '.join('%s %.4f' % (m, v[m][0]) for m in sorted(MODELS, key=lambda m: -v[m][0])))
v = {m: R[('E1_benchmark', m, 'mean', 'recall_O', 'user')] for m in MODELS}
print('E1 recall_O', ' > '.join('%s %.4f' % (m, v[m][0]) for m in sorted(MODELS, key=lambda m: -v[m][0])))
print('quantities of one model:', sorted({k[3] for k in R if k[0] == 'E2_primary' and k[1] == 'bspm'}))
for x in bad[:5]: print('BAD', x)
