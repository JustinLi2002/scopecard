"""Gowalla tier of reproduce.py. The analyses use the original stored scorer outputs."""
import csv
import json
import math
from pathlib import Path
import shutil

ABS_TOL = 1e-12
FIELDS = 'design estimand subject seed quantity value lo hi n_queries cluster'.split()
TABLES = {'pairs_body', 'models_auc', 'models_top20', 'pairs', 'pairs_top20',
          'sensitivity', 'posthoc', 'seeds', 'e1_pairs', 'training'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare_records(new, stored, count):
    def load(path):
        with path.open(encoding='utf-8', newline='') as stream:
            rows = csv.DictReader(stream, delimiter='\t')
            check(rows.fieldnames == FIELDS, f'bad header in {path}')
            out = {}
            for r in rows:
                key = tuple(r[k] for k in FIELDS[:5] + ['cluster'])
                check(None not in r and None not in r.values() and key not in out, f'malformed or duplicate row {key}')
                out[key] = r
            check(len(out) == count, f'{path}: expected {count} rows, found {len(out)}')
            return out

    a, b = load(new), load(stored)
    check(a.keys() == b.keys(), 'record keys differ')
    largest = 0.0
    for key, row in b.items():
        check(a[key]['n_queries'] == row['n_queries'], f'{key}: n_queries differs')
        for col in ('value', 'lo', 'hi'):
            x, y = a[key][col], row[col]
            if x == y:
                continue
            delta = abs(float(x) - float(y))
            check(math.isfinite(delta) and delta <= ABS_TOL, f'{key}: {col} differs ({x} vs {y})')
            largest = max(largest, delta)
    return f'{count} records, max absolute difference {largest:.3g}'


def tier_gowalla(runner, fetch, api):
    """Use the host runner's checked downloads, subprocess isolation and failure/timing reports."""
    root, scripts = Path(api.ROOT), Path(api.SCRIPTS)
    ref = Path(api.RESULTS) / 'gowalla'
    earlier = Path(api.DATA) / 'hpc_fetch' / 'gw_20261210' / 'runs'
    target_ref = Path(api.RESULTS) / 'gowalla_target'
    work = Path(runner.out) / 'gowalla'
    target, main, post = work / 'target', work / 'analysis', work / 'posthoc' / 'analysis'
    snap = Path(api.data('recsys/raw_gowalla/loc-gowalla_totalCheckins.txt.gz'))
    release = Path(api.data('recsys/lightgcn/gowalla'))
    compute = Path(api.RESULTS) / 'compute'
    sums = root / 'SHA256SUMS'
    env = dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def step(name, fn):
        def guarded():
            try:
                return fn()
            except (ValueError, KeyError, TypeError, csv.Error) as e:
                raise api.StepFailed(str(e)) from e
        return runner.step('gowalla: ' + name, guarded)

    def run(script, *args, folder=scripts):
        args = ['-E', '-P', str(folder / (script + '.py')), *map(str, args)]
        return runner.run('gw_' + script, args, env=env)

    def integrity():
        check(sums.is_file() and ref.is_dir(), 'run this tier from the archive containing Gowalla')
        check(not work.resolve().is_relative_to(Path(api.P4).resolve()), 'choose an output outside experiments/')
        return api.check_hash_list(str(root), str(sums))

    if not step('archive checksums', integrity):
        return
    if not step('pinned inputs', api.check_inputs('cards', fetch, {'gowalla-checkins', 'gowalla-release'})):
        return

    def build():
        run('build_gowalla_target', snap, release, target)
        return api.check_hash_list(str(target), str(target_ref / 'target_files.sha256'))

    def accept():
        run('accept_gowalla_target', snap, release, target, '--card', root / 'tool/library/cards/gowalla.json',
            '--reference', target_ref / 'target_files.sha256')
        actual = read(target / 'acceptance.json')
        expected = read(target_ref / 'acceptance.json')
        other = read(ref / 'cluster_acceptance.json')
        key = '8 byte-identical rebuild'
        expected['checks'][key] = other['checks'][key]
        check(len(actual['checks']) == 8 and all(item['passed'] is True for item in actual['checks'].values())
              and actual['all_passed'] and actual == expected, 'acceptance differs from stored checks')
        return '8 checks, including the library card and independent target hashes'

    def gate():
        digest = api.sha256(target / 'target_files.sha256')
        for k, published in ((2, .1777), (3, .1823)):
            rel = f'gate/K{k}/meta.json'
            g = read(earlier / rel)
            check(g == read(ref / 'runs' / rel) and g['target_files_sha256'] == digest and g['K'] == k
                  and abs(g['gate_best_recall20'] - published) <= .005, f'gate K={k} failed')
        for phase in ('E1', 'E2'):
            for m in ('random', 'popularity'):
                c = read(earlier / 'checks' / f'brute_{phase}_{m}' / 'checks.json')
                check(c['kind'] == phase and c['source']['model'] == m and c['passed'] is True
                      and c['target_files_sha256'] == digest and c['users'] == 500
                      and c['constructed_ties']['passed'] and not any(c['mismatching_rows'].values())
                      and c['o_prefix_violations'] == 0, f'stored scorer check failed: {phase}/{m}')
        return 'two stored gate runs and four stored 500-user scorer checks'

    def provenance(new, old):
        x, y = read(new / 'analysis.json'), read(old / 'analysis.json')
        check(x['reps'] == y['reps'] == 2000, 'wrong bootstrap count')
        # The stored script hashes precede the replacement of internal paths in comments.
        with (root / 'COPY_MAP.tsv').open(encoding='utf-8', newline='') as f:
            mapping = {r['path']: r for r in csv.DictReader(f, delimiter='\t')}
        for name, h in y['code_sha256'].items():
            code = scripts / name
            row = mapping[code.relative_to(root).as_posix()]
            check(row['source_sha256'] == h and row['sha256'] == x['code_sha256'][name] == api.sha256(code),
                  f'unexpected code hash: {name}')
        check(x.pop('code_sha256').keys() == y.pop('code_sha256').keys(), 'script sets differ')
        versions = f"NumPy {y.pop('numpy')} -> {x.pop('numpy')}"
        k = 'largest_difference_from_main_S1'
        if k in y:
            check(abs(x.pop(k) - y.pop(k)) <= ABS_TOL, 'S1 cross-check differs')
        check(x == y, 'other analysis metadata differ')
        return versions

    def outputs(new, old, count, cats, extra=()):
        msg = compare_records(new / 'records.tsv', old / 'records.tsv', count)
        names = ['summary.md', 'categories.tsv', *extra]
        api.same_files(str(new), str(old), names)
        check(len((new / 'categories.tsv').read_bytes().splitlines()) == cats + 1, 'wrong category count')
        return f'{msg}, {cats} categories and summary identical, ' + provenance(new, old)

    def analyze():
        run('analyze_gowalla', ref / 'runs', target, main, '--tier', 1, '--reps', 2000)
        run('summarize_gowalla', main)
        return outputs(main, ref / 'analysis', 5169, 432, ['runs.tsv'])

    def local():
        for d in (ref / 'posthoc/counts').iterdir():
            if d.is_dir():
                check(read(d / 'meta.json')['main_counts_sha256'] ==
                      api.sha256(ref / 'runs/E2' / d.name / 'score/counts.npz'), 'unlinked S1 counts: ' + d.name)
        run('analyze_gowalla_local', ref / 'posthoc/counts', target, main, post, '--reps', 2000)
        return outputs(post, ref / 'posthoc/analysis', 1706, 144)

    def tables():
        dest = work / 'tables'
        run('gowalla_manuscript', 'tables', main, dest)
        check({p.stem for p in dest.glob('*.tex')} - {'tuning_screen','tuning_check'} == TABLES, 'unexpected set of tables')
        return api.same_files(str(dest), str(ref / 'tables'), sorted(n + '.tex' for n in TABLES))

    def tuning():
        stored = ref / 'tuning'
        dest = work / 'tuning'
        # Recreate the exact selection from training metadata before reading any tuned scores.
        dest.mkdir(parents=True, exist_ok=True)
        args = ['--target', target, '--base', ref/'runs', '--records', ref/'analysis/records.tsv',
                '--out', dest]
        for f in (stored/'runs').glob('*/E2/*/meta.json'):
            copy = dest/f.relative_to(stored)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, copy)
        run('gowalla_sensitivity', 'select', *args)
        api.same_files(str(dest), str(stored), ['selection.json'])
        for f in (stored/'runs').glob('*/E2/*/score/*'):
            copy = dest/f.relative_to(stored)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, copy)
        run('gowalla_sensitivity', 'analyze', *args)
        new, old = dest / 'analysis', stored / 'analysis'
        def keyed(p):
            with p.open(encoding='utf-8', newline='') as f:
                reader = csv.DictReader(f, delimiter='\t')
                check(reader.fieldnames == 'cluster scenario seeds quantity value lo hi'.split(), 'bad tuning header')
                out = {}
                for row in reader:
                    key = tuple(row[k] for k in reader.fieldnames[:4])
                    check(None not in row and None not in row.values() and key not in out, 'bad tuning record')
                    out[key] = tuple(float(row[k]) for k in reader.fieldnames[4:])
                check(len(out) == 1592, 'incomplete tuning records')
                return out
        a, b = keyed(new/'records.tsv'), keyed(old/'records.tsv')
        check(a.keys() == b.keys(), 'different tuning keys')
        worst = 0.
        for key in a:
            for i, (x,y) in enumerate(zip(a[key],b[key])):
                if key[3] == 'delta_O_sign_flips' and i > 0:
                    check(math.isnan(x) and math.isnan(y), 'unexpected sign statistic endpoints')
                    continue
                error = abs(x-y)
                check(math.isfinite(error) and error <= ABS_TOL, 'tuning mismatch ' + str(key))
                worst = max(worst, error)
        api.same_files(str(new), str(old), ['runs.tsv', 'summary.md', 'decisions.tsv'])
        check(len((new/'decisions.tsv').read_bytes().splitlines()) == 169, 'wrong tuning decision count')
        check((new/'runs.tsv').read_bytes() == (compute/'gowalla_tuning_runs.tsv').read_bytes(),
              'GPU accounting differs from tuning runs')
        run('gowalla_tuning_tables', dest, work/'tables')
        api.same_files(str(work/'tables'), str(ref/'tables'), ['tuning_screen.tex', 'tuning_check.tex'])
        return f'validation choices identical, 1592 records, max difference {worst:.3g}, 168 decisions, 2 tables'

    def hours():
        out, code = work / 'results/compute', work / 'scripts'
        out.mkdir(parents=True, exist_ok=True)
        code.mkdir(exist_ok=True)
        for f in ('sacct_20261028.txt', 'sacct_gowalla_20261211.txt', 'e1_seed0_summary.txt',
                  'sacct_gowalla_tuning.txt', 'gowalla_tuning_runs.tsv'):
            shutil.copyfile(compute / f, out / f)
        for name in ('gpu_hours', 'gpu_hours_gowalla'):
            shutil.copyfile(scripts / (name + '.py'), code / (name + '.py'))
            run(name, folder=code)
        return api.same_files(str(out), str(compute), ['gpu_hours.md', 'gpu_hours_gowalla.md'])

    # Under --keep-going never let old output substitute for a failed prerequisite.
    if step('rebuild target', build) and step('acceptance', accept):
        step('stored gates and scorer checks', gate)
        step('synthetic cases and target tests', lambda: api.last_line(run('test_gowalla_analysis', '--target', target)))
        step('post hoc synthetic cases', lambda: api.last_line(run('test_gowalla_local', '--analysis-only')))
        if step('prespecified analysis', analyze) and step('post hoc degree matching', local):
            step('regenerate tables', tables)
        if step('tuning selection tests', lambda: run('test_gowalla_sensitivity') and 'selection tests passed'):
            step('exploratory E2 retuning', tuning)
    step('GPU-hours including retuning', hours)
    step('archive checksums after replay', integrity)
