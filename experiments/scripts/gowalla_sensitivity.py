"""Post hoc E2 retuning. See GOWALLA_E2_SENSITIVITY.md. No edits to the original analysis."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_gowalla as A
import gowalla_common as G

GRID = dict(base=(.001, .0001), lr_half=(.0005, .0001), lr_double=(.002, .0001),
            l2_half=(.001, .00005), l2_double=(.001, .0002))
DEPTHS = (2, 3)
SCREEN, CHECK = (0, 1), (2, 3, 4)
ALL = SCREEN + CHECK
TRIALS = list(itertools.product(list(GRID)[1:], DEPTHS, SCREEN))
TARGET = '8a66e88d583d8929372a7924eb0ebaf875b9c93f8ef1a1864c4d2ed22dd4dd69'
METRICS = {'auc': ('delta_O', 'delta_target'), 'recall': ('delta_recall_O', 'delta_recall_C'),
           'ndcg': ('delta_ndcg_O', 'delta_ndcg_C')}


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def code(component):
    digests = G.sha256_files([str(HERE / name) for name in
                             ('gowalla_common.py', 'gowalla_torch.py', component + '_gowalla.py')])
    # The anonymous copy renames the project directory in a comment. Match both
    # the distributed bytes and their recorded originals, as in the main replay.
    root = HERE.parent.parent
    mapping = root / 'COPY_MAP.tsv'
    if HERE.parent.name == 'experiments':
        with mapping.open(encoding='utf-8', newline='') as f:
            entries = {r['path']: r for r in csv.DictReader(f, delimiter='\t')}
        for name, current in digests.items():
            row = entries[(HERE / name).relative_to(root).as_posix()]
            need(row['sha256'] == current, 'review copy hash mismatch: ' + name)
            digests[name] = row['source_sha256']
    return digests


def path(args, cfg, k, seed):
    root = args.base if cfg == 'base' else args.out / 'runs' / cfg
    return root / 'E2' / ('lgcn%d_s%d' % (k, seed))


def validate(tm, cfg, k, seed):
    lr, reg = GRID[cfg]
    expected = dict(kind='E2', K=k, seed=seed, config=dict(A.CONFIG, lr=lr, regs=reg),
                    target_files_sha256=TARGET, code_sha256=code('train'), train_pairs=3683081,
                    n_users=107092, n_items=1280969, batches_per_epoch=1799, numpy='1.26.4',
                    torch='2.4.0+cu124')
    for key, val in expected.items():
        need(tm[key] == val, f'{cfg} K{k} s{seed}: wrong {key}')
    hist = tm['history']
    need(len(hist) in range(5, 101) and tm['epochs_run'] == len(hist)*10, 'epoch count')
    best = -1.
    bad = 0
    for i, row in enumerate(hist, 1):
        epoch, val = row[:2]
        need(epoch == i*10 and 0 <= val <= 1 and np.isfinite(row).all() and bad < 5, 'invalid history')
        if val > best:
            best, at, bad = val, epoch, 0
        else:
            bad += 1
    need((bad == 5 and tm['stopped'] == 'early_stopping') or
         (bad < 5 and len(hist) == 100 and tm['stopped'] == 'max_epochs'), 'incorrect stop')
    need(tm['best_valid_recall20'] == best and tm['best_epoch'] == at and
         len(tm['best_sha256']) == 64, 'wrong checkpoint')
    return best


def training(args, trial):
    tm = A.read_json(path(args, *trial) / 'meta.json')
    validate(tm, *trial)
    return tm


def choose(scores):
    need(set(scores) == set(itertools.product(GRID, DEPTHS, SCREEN)), 'incomplete grid')
    need(all(0 <= v <= 1 for v in scores.values()), 'invalid validation recall')
    means = {str(k): {c: math.fsum(scores[c, k, s] for s in SCREEN)/len(SCREEN) for c in GRID}
             for k in DEPTHS}
    return dict(means=means, selected={k: max(d, key=d.get) for k, d in means.items()})


def selection(args, write=False):
    # This function reads training metadata only, including for previously scored base checkpoints.
    keys = list(itertools.product(GRID, DEPTHS, SCREEN))
    meta = {t: training(args, t) for t in keys}
    lock = choose({t: meta[t]['best_valid_recall20'] for t in keys})
    lock['inputs'] = {'%s_K%d_s%d' % t: G.sha256_file(path(args, *t) / 'meta.json') for t in keys}
    lock['target'] = TARGET
    lock['grid'] = {k: list(v) for k, v in GRID.items()}
    dest = args.out / 'selection.json'
    if write and not dest.exists():
        with dest.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(lock, f, indent=2)
    need(A.read_json(dest) == lock, 'selection lock differs')
    return lock['selected']


def fit(args, t):
    c, k, s = t
    need(c != 'base', 'base is read-only')
    d = path(args, *t)
    if not (d / 'meta.json').is_file():
        lr, reg = GRID[c]
        subprocess.run([sys.executable, '-I', '-B', str(HERE/'train_gowalla.py'), '--target', str(args.target),
                        '--kind', 'E2', '--K', str(k), '--seed', str(s), '--out', str(d),
                        '--lr', str(lr), '--decay', str(reg)], check=True)
    tm = training(args, t)
    need(G.sha256_file(d/'best.pt') == tm['best_sha256'], 'checkpoint hash mismatch')


def score_meta(d, tm):
    sm = A.read_json(d/'score'/'meta.json')
    src = sm['source']
    need(sm['mode'] == 'full' and sm['kind'] == 'E2' and sm['passed'] is True and
         sm['code_sha256'] == code('score') and sm['target_files_sha256'] == TARGET and
         src['model'] == 'run' and src['epoch'] == tm['best_epoch'] and
         all(src[k] == tm[k] for k in ('K', 'seed', 'best_sha256')), 'scorer provenance')
    return sm


def score(args, t):
    d = path(args, *t)
    need(t[0] != 'base', 'base is read-only')
    tm = training(args, t)
    need(G.sha256_file(d/'best.pt') == tm['best_sha256'], 'checkpoint hash mismatch')
    if not (d/'score'/'meta.json').is_file():
        subprocess.run([sys.executable, '-I', '-B', str(HERE/'score_gowalla.py'), '--target', str(args.target),
                        '--kind', 'E2', '--mode', 'full', '--model', 'run', '--run', str(d),
                        '--out', str(d/'score')], check=True)
    sm = score_meta(d, tm)
    for name in ('counts.npz', 'topk.npz'):
        need(G.sha256_file(d/'score'/name) == sm['files_sha256'][name], 'score hash mismatch')


def follow(args, index):
    picked = selection(args)
    for t in TRIALS[index::8]:
        score(args, t)
    jobs = list(itertools.product(DEPTHS, CHECK))
    if index < len(jobs):
        k, s = jobs[index]
        t = (picked[str(k)], k, s)
        if t[0] != 'base':
            fit(args, t)
            score(args, t)


def derive(m):
    v = A.pair_derive(m)
    for metric, (o, c) in METRICS.items():
        v[metric+'_shift'] = v[c] - v[o]
        v[metric+'_absolute_change'] = np.abs(v[c]) - np.abs(v[o])
    return v


def estimate(boot, cols):
    names = list(cols)
    pt, rp, n = boot.means(np.stack(list(cols.values()), axis=1))
    vals = derive(dict(zip(names, np.vstack([pt, rp]).T)))
    need(n == 29858 and all(np.isfinite(v).all() for v in vals.values()), 'missing users or nonfinite estimate')
    return vals


def bounds(v):
    return (float(v[0]), *np.percentile(v[1:], [2.5, 97.5]).tolist())


def rows_for(vals, key, rows, cats, diff=False):
    for q, v in vals.items():
        if not diff or q in DIFF:
            rows.append((*key, q, *bounds(v)))
    if not diff:
        delta = vals['delta_O']
        frac = float(np.mean(np.sign(delta[1:]) != np.sign(delta[0])))
        rows.append((*key, 'delta_O_sign_flips', frac, np.nan, np.nan))
        if abs(vals['delta_target'][0]) > 1e-12:
            need((vals['margin'][0] > 0) == (delta[0] * vals['delta_target'][0] < 0), 'wrong margin sign')
        for metric, (o, c) in METRICS.items():
            cats.append((*key, metric, A.category(bounds(vals[o]), bounds(vals[c])),
                         int(vals[o][0] * vals[c][0] < 0)))


DIFF = [x for pair in METRICS.values() for x in pair] + [
    m + suffix for m in METRICS for suffix in ('_shift', '_absolute_change')]


def columns(data, cfg, seeds):
    return A.pair_cols(*(A.mean_of([data[cfg[str(k)], k, s] for s in seeds])
                         for k in (3, 2)), 'primary')


def scenarios(picked, baseline):
    choices = {'base': {'2': 'base', '3': 'base'}}
    if not baseline:
        choices['selected'] = picked
        choices.update({c: {'2': c, '3': c} for c in GRID if c != 'base'})
    for name, choice in choices.items():
        for s in (ALL if name in ('base', 'selected') else SCREEN):
            yield name, choice, str(s), (s,)
        yield name, choice, 'screen', SCREEN
        if name in ('base', 'selected'):
            yield name, choice, 'check', CHECK
            yield name, choice, 'mean', ALL


def table(file, header, rows):
    with file.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)


def analyze(args, baseline=False):
    picked = None if baseline else selection(args)
    plan = list(scenarios(picked, baseline))
    tg = A.Target(args.target)
    data, runs, rows, cats = {}, [], [], []
    for _, cfg, _, seeds in plan:
        for k, s in itertools.product(DEPTHS, seeds):
            t = (cfg[str(k)], k, s)
            if t in data:
                continue
            d = path(args, *t)
            tm = training(args, t)
            sm = score_meta(d, tm)
            u = A.load_score(d/'score', 'E2', tg)
            data[t] = A.user_values(u, 'primary')
            runs.append((*t, *GRID[t[0]], tm['best_valid_recall20'], tm['best_epoch'], tm['stopped'],
                         tm['epochs_run'], tm['train_seconds'], sm['seconds'], tm['best_sha256']))
    for cluster, labels in [('user', np.arange(tg.Q)), ('home_cell', tg.home)]:
        boot = A.Boot(labels, 2000, 'gowalla|'+cluster)
        ref = {}
        for name, cfg, seed, group in plan:
            vals = estimate(boot, columns(data, cfg, group))
            rows_for(vals, (cluster, name, seed), rows, cats)
            if name == 'base':
                ref[seed] = vals
            elif name == 'selected':
                change = {q: vals[q]-ref[seed][q] for q in DIFF}
                rows_for(change, (cluster, 'selected_minus_base', seed), rows, cats, True)
        del boot
    compare_base(args.records, rows)
    out = args.out/('baseline_check' if baseline else 'analysis')
    out.mkdir(parents=True, exist_ok=True)
    table(out/'records.tsv', 'cluster scenario seeds quantity value lo hi', rows)
    table(out/'decisions.tsv', 'cluster scenario seeds metric category sign_change', cats)
    table(out/'runs.tsv', 'setting K seed lr l2 valid_recall20 best_epoch stopped epochs train_s score_s best_sha256', runs)
    lines = ['# Gowalla E2 exploratory sensitivity', '', 'K=3 minus K=2. Paired user intervals, seeds held fixed.',
             'Check uses seeds 2–4. Screen uses seeds 0–1. Mean uses all five. Intervals are unadjusted.', '']
    if picked:
        lines += ['Validation choices: K=2 '+picked['2']+', K=3 '+picked['3']+'.', '']
    lines += ['|Scenario|Seeds|AUC gap O|AUC gap C|Change in absolute AUC gap|Recall gap O|Recall gap C|',
              '|---|---|---|---|---|---|---|']
    index = {r[:4]:r[4:] for r in rows}
    for scenario in ('base','selected','selected_minus_base','lr_half','lr_double','l2_half','l2_double'):
        for group in ('check', 'mean', 'screen'):
            if ('user', scenario, group, 'delta_O') not in index:
                continue
            cells = ['%+.6f [%+.6f, %+.6f]' % index['user',scenario,group,q] for q in
                     ('delta_O','delta_target','auc_absolute_change','delta_recall_O','delta_recall_C')]
            lines.append('|'+'|'.join([scenario,group]+cells)+'|')
    (out/'summary.md').write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
    print('checked', len(data), 'runs;', len(rows), 'rows;', len(cats), 'decisions')


def compare_base(records, rows):
    with records.open(encoding='utf-8', newline='') as f:
        ref = {(r['cluster'],r['seed'],r['quantity']):[float(r[x]) for x in ('value','lo','hi')]
               for r in csv.DictReader(f, delimiter='\t') if r['estimand']=='E2_primary'
               and r['subject']=='lgcn3-lgcn2'}
    obs = {(r[0],r[2],r[3]):r[4:] for r in rows if r[1]=='base'}
    need(all((cl,s,q) in ref for cl,s,q in itertools.product(('user','home_cell'),
         ('0','1','2','3','4','mean'),('delta_O','delta_target','delta_recall_O','delta_recall_C'))),
         'incomplete reference')
    need(ref.keys() <= obs.keys(), 'missing base results')
    need(len(ref) == 228 and all(np.array_equal(np.isnan(v), np.isnan(obs[k])) for k,v in ref.items()),
         'wrong row count or missingness')
    worst = max(abs(x-y) for key,val in ref.items() for x,y in zip(val,obs[key]) if not math.isnan(x))
    need(worst <= 1e-9, 'base replay mismatch '+str(worst))
    print('base reproduced', len(ref), 'rows, max absolute error', worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=('screen', 'select', 'follow', 'analyze', 'baseline', 'preflight'))
    ap.add_argument('--target', required=True, type=Path)
    ap.add_argument('--base', required=True, type=Path)
    ap.add_argument('--records', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--index', type=int, default=-1)
    args = ap.parse_args()
    need(G.sha256_file(args.target/'target_files.sha256') == TARGET, 'wrong target')
    for protected in (args.target, args.base, args.records.parent):
        need(not args.out.resolve().is_relative_to(protected.resolve()), 'output overlaps original data')
    if args.phase == 'preflight':
        for k,s in itertools.product(DEPTHS, ALL):
            training(args, ('base', k, s))
    elif args.phase == 'screen':
        need(0 <= args.index < len(TRIALS), 'bad index')
        fit(args, TRIALS[args.index])
    elif args.phase == 'select':
        selection(args, write=True)
    elif args.phase == 'follow':
        need(0 <= args.index < 8, 'bad index')
        follow(args, args.index)
    else:
        analyze(args, args.phase=='baseline')


if __name__ == '__main__':
    main()
