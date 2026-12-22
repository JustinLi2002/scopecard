"""Post hoc simultaneous intervals for primary E2 AUC, by benchmark.

Run joint_auc.py OUTPUT_DIRECTORY [--verify REFERENCE_DIRECTORY].
Only saved scorer outputs are needed. The bootstrap holds the fitted models fixed.
"""
import argparse
import csv
import itertools
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_wn18rr as wn

base = Path(__file__).resolve().parents[1]
results = base / 'results'
gw = results / 'gowalla'
if not (gw/'runs/E2').is_dir():
    gw = base/'pilot_data/hpc_fetch/gw_20261211'
FIELDS = ('benchmark','pair','quantity','estimate','joint95_lo','joint95_hi',
          'excludes_zero','n_clusters','family_size','critical_value')
REPS, SEED = 10000, 20261217


def check(name, x, pairs, archive, keys):
    """Rows are independent resampling units. Adjacent columns are O and C."""
    with archive.open(encoding='utf8') as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t')
                if (r['design'],r['estimand'],r['cluster']) == keys and r['seed']=='mean']
    for i,pair in enumerate(pairs):
        for j,field in enumerate(('delta_O','delta_target')):
            ref = [float(r['value']) for r in rows
                   if r['subject']=='-'.join(pair) and r['quantity']==field]
            if len(ref)!=1 or not abs(ref[0] - x[:,2*i+j].mean()) < 1e-9:
                raise ValueError((name, pair, field, ref))
    o, c = x[:,::2], x[:,1::2]
    v = np.column_stack([o, c, c-o])
    n, size = v.shape
    mean = v.mean(axis=0)
    se = v.std(axis=0, ddof=1) / np.sqrt(n)
    if not np.all(se > 0):
        raise ValueError('Empty or degenerate column')
    # Common bootstrap weights and fixed original standard errors.
    z = (v-mean) / n / se
    rng = np.random.default_rng(SEED)
    maxima = []
    for _ in range(REPS // 50):
        indices = rng.integers(0,n,size=(50,n))
        counts = np.bincount((indices + np.arange(50)[:,None]*n).ravel(),
                             minlength=50*n).reshape(50,n)
        maxima.extend(np.abs(counts @ z).max(axis=1))
    cutoff = np.quantile(maxima, 0.95)
    output = []
    for i,pair in enumerate(pairs):
        for j,field in enumerate(('delta_O','delta_target','delta_target_minus_delta_O')):
            index = j * len(pairs) + i
            point, width = mean[index], cutoff*se[index]
            lo, hi = point-width, point+width
            output.append((name, '-'.join(pair), field, *[f'{a:.12g}' for a in (point,lo,hi)],
                             int(lo>0 or hi<0), n, size, f'{cutoff:.8f}'))


    return output


def wordnet():
    root = results/'wn18rr_runs/E2'
    models = {}
    ids = None
    for m in ('popularity','transe','conve','distmult','rescal','complex'):
        values = []
        for seed in range(1 if m=='popularity' else 5):
            q,t,s,_,counts = wn.load_score(root/f'{m}_s{seed}'/'score_bench_test')
            if ids is None:
                ids = (q,t,s)
            if not all(np.array_equal(a,b) for a,b in zip(ids,(q,t,s))):
                raise ValueError('Inconsistent queries')
            v = wn.per_query(counts,'primary')
            values.append(np.column_stack([v['auc_O'],v['auc_C']]))
        models[m] = np.mean(values,axis=0)
    pairs = list(itertools.combinations(models,2))
    x = np.column_stack([models[i]-models[j] for i,j in pairs])
    unique, inv, count = np.unique(t,return_inverse=True,return_counts=True)
    if len(unique)!=3133 or not np.all(count==2):
        raise ValueError('Expected two queries per triple')
    x = x[np.argsort(inv)].reshape(len(unique),2,-1).mean(axis=1)
    return check('WN18RR', x, pairs, results/'wn18rr_analysis/records.tsv',
          ('E2','primary','triple'))


def gowalla():
    root = gw
    models = {}
    for m in ('lgcn3','lgcn2','mf','popularity'):
        values = []
        for seed in range(1 if m=='popularity' else 5):
            with np.load(root/'runs/E2'/f'{m}_s{seed}'/'score/counts.npz',
                         allow_pickle=False) as a:
                q = a['q'].astype('int64')
                users, starts, npos = np.unique(q,return_index=True,return_counts=True)
                if not np.array_equal(users,np.arange(29858)) or np.any(q[1:]<q[:-1]):
                    raise ValueError('User order')
                n = a['main_n'][starts].astype('int64')
                if not np.array_equal(a['main_n'],n[q]):
                    raise ValueError('Candidate count varies within a user')
                loss = np.add.reduceat(a['main_above'] + .5*a['main_ties'], starts, axis=0)
                values.append(np.column_stack([1-loss[:,0]/(npos*n[:,0]),
                                              1-loss.sum(1)/(npos*n.sum(1))]))
        models[m] = np.mean(values,axis=0)
    pairs = list(itertools.combinations(models,2))
    x = np.column_stack([models[i]-models[j] for i,j in pairs])
    return check('Gowalla', x, pairs, root/'analysis/records.tsv',
          ('gowalla','E2_primary','user'))



NAMES = dict(popularity='Popularity', transe='TransE', conve='ConvE', distmult='DistMult',
             rescal='RESCAL', complex='ComplEx', lgcn2='$K{=}2$', lgcn3='$K{=}3$', mf='MF')


def table(records):
    lines = [r'\begin{tabular}{@{}lrrr@{}}', r'\toprule',
             r'Pair & $\Delta_O$ & $\Delta_{\rm target}$ & $\Delta_{\rm target}-\Delta_O$ \\', r'\midrule']
    for dataset, group in itertools.groupby(records, key=lambda r:r[0]):
        lines.append(r'\multicolumn{4}{@{}l}{\textit{' + dataset + r'}} \\')
        for pair, block in itertools.groupby(group, key=lambda r:r[1]):
            line = ' $-$ '.join(NAMES[p] for p in pair.split('-'))
            # The table reports intervals. A common multiplier keeps small endpoints legible.
            for row in block:
                lo, hi = (float(v)*1000 for v in row[4:6])
                line += ' & $[' + f'{lo:+.3f}, {hi:+.3f}' + ']$'
            lines.append(line + r' \\')
        if dataset == 'WN18RR':
            lines.append(r'\midrule')
    return '\n'.join(lines+[r'\bottomrule', r'\end{tabular}', ''])


def verify(records, ref):
    with (ref/'intervals.tsv').open(encoding='utf8',newline='') as f:
        reader = csv.reader(f,delimiter='\t')
        if next(reader) != list(FIELDS):
            raise ValueError('Wrong interval header')
        stored = list(reader)
    if len(stored) != len(records) or len(records) != 63:
        raise ValueError('Expected 63 contrasts')
    for x,y in zip(stored,records):
        if len(x)!=len(FIELDS) or x[:3]!=list(y[:3]) or x[6:9]!=list(map(str,y[6:9])):
            raise ValueError(('Key, decision or family size differs',x,y))
        for j in (3,4,5,9):
            if not abs(float(x[j])-float(y[j])) <= 1e-12:
                raise ValueError(('Numerical mismatch',x,y))
    if (ref/'intervals.tex').read_bytes() != table(records).encode('utf8'):
        raise ValueError('Different simultaneous interval table')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    ap.add_argument('--verify',type=Path)
    args = ap.parse_args()
    if args.verify and args.out.resolve()==args.verify.resolve():
        ap.error('Use a separate output directory')
    records = wordnet() + gowalla()
    if args.verify:
        verify(records,args.verify)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'intervals.tsv').open('w',encoding='utf8',newline='') as f:
        w = csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(FIELDS)
        w.writerows(records)
    (args.out/'intervals.tex').write_bytes(table(records).encode('utf8'))
    print(f'{len(records)} simultaneous intervals, {REPS} paired draws per benchmark, 1 table')


if __name__ == '__main__':
    main()
