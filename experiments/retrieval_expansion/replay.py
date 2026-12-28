"""Offline checks of the NanoBEIR study and of the six-model study on Gowalla, from stored outputs. CPU only, no download.

python -E -P -B replay.py analysis|recheck|paper|cards|figures|gowalla OUT        (reproduce.py calls the steps)
  analysis  runs the prespecified analysis (analyze.py, unchanged) again from the per-query scores and compares its tables with the stored ones
  recheck   runs the separate implementations: recheck_results.py, recheck_counts.py, recheck_more.py; derives the kept shares from the ranked lists
  paper     writes the numbers and the eight LaTeX tables of the study again
  cards     checks the 13 scope cards against ScopeCard and against the counts that prepare.py made with other code
  figures   draws the figures of the paper that show NanoBEIR, WN18RR's histograms, COCO and the ten benchmarks
  gowalla   writes the numbers and tables of the six-model study again from its records, and recomputes its differences and outcomes
Everything is written below OUT. Files of the supplement are only read: programs that write next to themselves run in a copy.
"""
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__:
    raise SystemExit('Run without -O: the checks are assertions.')
HERE = Path(__file__).resolve().parent                    # experiments/retrieval_expansion
EXP = HERE.parent
STORED, GOWALLA, FIGURES = HERE / 'stored', EXP / 'gowalla_expansion', EXP / 'manuscript/figures'
TABLES = ('scores', 'pairs', 'collections', 'metrics', 'decisions', 'budget', 'bands', 'rule')
MORE = ('models', 'counts', 'pairs', 'joint', 'sensitivity', 'pairs_top20', 'e1_pairs', 'exceptions')


def rows(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def run(script, *args, cwd=None, expect=None):
    r = subprocess.run([sys.executable, '-E', '-P', '-B', '-X', 'utf8', str(script), *map(str, args)], cwd=cwd, capture_output=True, text=True, encoding='utf8')
    print(f'--- {Path(script).name}\n{r.stdout}{r.stderr}', flush=True)
    if r.returncode or (expect and not re.search(rf'^{expect}\b', r.stdout, re.M)):
        raise SystemExit(f'{Path(script).name} failed or did not print {expect}')
    return r.stdout


def same_table(name, new, tol):
    """Text and whole numbers must be equal; other numbers may differ by tol (the per-query scores are stored in single precision)."""
    old, worst = rows(STORED / 'results' / name), 0.
    assert len(new) == len(old) > 0 and [list(r) for r in new[:1]] == [list(r) for r in old[:1]], name
    for a, b in zip(new, old):
        for k in b:
            x = a[k]
            if isinstance(x, float):
                d = abs(x - float(b[k]))
                assert math.isfinite(d) and d <= tol * max(1, abs(x)), (name, k, x, b[k])
                worst = max(worst, d)
            else:
                assert str(x) == b[k], (name, k, x, b[k])
    print(f'{name}: {len(old)} rows, largest difference {worst:.1e}', flush=True)


def analysis(out):
    import numpy as np
    sys.path.insert(0, str(HERE))
    import analyze
    from systems import DATASETS, SYSTEMS
    with np.load(STORED / 'results/queries.npz', allow_pickle=False) as z:
        V = {tuple(k.split('/')): z[k].astype(float) for k in z.files}
    systems, D = list(SYSTEMS), {}
    for n in DATASETS:
        D[n] = dict(rows={s: {k: v for (d, t, k), v in V.items() if (d, t) == (n, s)} for s in systems}, n_nano=len(V[n, systems[0], 'ndcg_O']))
    queries, everything = sum(d['n_nano'] for d in D.values()), sum(len(V[n, systems[0], 'ndcg_F']) for n in D)
    print(len(D), 'collections,', len(systems), 'systems,', queries, 'kept queries,', everything, 'queries in all')
    summary = json.loads((STORED / 'results/summary.json').read_text(encoding='utf8'))
    res = out / 'results'
    res.mkdir(parents=True, exist_ok=True)
    for key in ('ndcg', 'mrr', 'recall', 'recall100'):
        new, scores, crit = analyze.pairs(D, systems, key)
        analyze.write(res / f'pairs_{key}.tsv', new)
        same_table(f'pairs_{key}.tsv', new, 1e-3)
        if key == 'ndcg':
            assert abs(crit - summary['simultaneous_critical_value']) < 1e-3 and all(abs(v - summary['scores'][c][s]) < 1e-4 for c, m in scores.items() for s, v in m.items())
            assert sum(r['doc_resolved'] for r in new) == summary['resolved_document_effects'] and sum(r['order_change'] for r in new) == summary['order_changes']
            dec, best = analyze.decisions(new, scores)
            assert best['best'] == summary['best'] and best['opposite_order'] == summary['opposite_order']
            assert all(abs(best[k][c] - summary[k][c]) < 1e-3 for k in ('regret_full_points', 'largest_opposite_gap') for c in best[k])
            analyze.write(res / 'decisions.tsv', dec)
            same_table('decisions.tsv', dec, 0)
    per = [dict(dataset=n, system=s, **{c: 100 * float(d['rows'][s][k].mean()) for c, k in (('released', 'ndcg_R'), ('nano_binary', 'ndcg_O_binary'), ('nano', 'ndcg_O'), ('nano_queries_full_corpus', 'ndcg_C'), ('full', 'ndcg_F'))}) for n, d in D.items() for s in systems]
    analyze.write(res / 'systems_by_dataset.tsv', per)
    same_table('systems_by_dataset.tsv', per, 1e-3)
    hist = analyze.histograms(D, systems)
    analyze.write(res / 'histograms.tsv', hist)
    same_table('histograms.tsv', hist, 0)
    print(f"ANALYSIS_OK {queries} kept of {everything} queries, {len(systems)} systems, 120 pairs at four stages, {summary['resolved_document_effects']} changes resolved, decisions and histograms equal")


def scratch(out):
    """A folder that is removed at the end. On a network drive the removal can fail, which says nothing about the checks."""
    return tempfile.TemporaryDirectory(dir=out, ignore_cleanup_errors=True)


def workspace(tmp):
    """The part of the supplement that the paper's programs read, in a folder that may be written to."""
    exp = Path(tmp) / 'experiments'
    shutil.copytree(HERE, exp / 'retrieval_expansion', ignore=shutil.ignore_patterns('__pycache__', 'cards', 'slurm'))
    return exp


def lists():
    """kept.tsv, rule.tsv, the kept shares of systems.tsv and the changes of the scores, from the ranked lists and the per-query scores."""
    import numpy as np
    sys.path.insert(0, str(HERE))
    from systems import DATASETS, SYSTEMS
    near = lambda a, b, what: math.isclose(a, float(b), rel_tol=2e-5, abs_tol=1e-6) or sys.exit(f'{what}: {a} here, {b} stored')
    with np.load(STORED / 'export_lists.npz', allow_pickle=False) as z, np.load(STORED / 'results/queries.npz', allow_pickle=False) as v:
        flags, rank, change = {}, {}, {}
        for n in DATASETS:
            for s in SYSTEMS:
                size = z[f'{n}/{s}/length']
                kept, judged = (np.unpackbits(z[f'{n}/{s}/{k}'], axis=1)[:, :size.max()].astype(bool) for k in ('kept', 'judged'))
                flags[n, s] = [k[:m][~j[:m]] for k, j, m in zip(kept, judged, size)]              # documents not judged relevant, best first
                best = z[f'{n}/{s}/best_rank'].astype(int)
                rank[n, s] = np.where(best == 0, 10 ** 6, best)
        for s in SYSTEMS:
            change[s] = 100 * np.mean([v[f'{n}/{s}/ndcg_C'].astype(float).mean() - v[f'{n}/{s}/ndcg_O'].astype(float).mean() for n in DATASETS])
    share = lambda n, s, k: float(np.mean([f[:k].mean() for f in flags[n, s]]))
    kept, rule = rows(STORED / 'builders/kept.tsv'), rows(STORED / 'builders/rule.tsv')
    for r in kept:
        near(share(r['dataset'], r['system'], int(r['depth'])), r['kept'], ('kept', *r.values()))
    for r in rows(STORED / 'results/systems.tsv'):
        for k in (10, 100):
            near(float(np.mean([share(n, r['system'], k) for n in DATASETS])), r[f'top{k}_kept'], ('kept', r['system'], k))
    for r in rule:                                                                                  # the size of the pooled lists is the stored one
        found = np.min([rank[r['dataset'], s] for s in dict(both=('bm25', 'gte-large')).get(r['lists'], (r['lists'],))], axis=0) <= int(r['depth'])
        both, a, b = int(found.sum()), len(found), int(r['pool'])
        assert a == int(r['retained']), r
        for x, k in ((both / a, 'covers_retained'), (both / b, 'pool_kept'), (both / (a + b - both), 'jaccard')):
            near(x, r[k], ('rule', *r.values()))
    for r in rows(STORED / 'builders/changes.tsv'):
        assert abs(change[r['system']] - float(r['change'])) < 1e-3, r
    print(f'LISTS_OK {len(kept)} kept shares, {len(rule)} comparisons with pooled lists and {len(change)} changes of a score derived again', flush=True)


def recheck(out):
    lists()
    run(HERE / 'added/recheck_results.py', STORED / 'results', expect='RECHECK_OK')
    run(HERE / 'added/recheck_counts.py', STORED / 'export_lists.npz', STORED / 'results', expect='COUNTS_OK')
    with scratch(out) as tmp:
        study = workspace(tmp) / 'retrieval_expansion'
        (study / 'added/recheck_more.json').unlink()
        text = run(study / 'added/recheck_more.py', study / 'stored/results', study / 'stored/export_lists.npz', expect='MORE_OK')
        new = json.loads((study / 'added/recheck_more.json').read_text(encoding='utf8'))
    same_numbers(new, json.loads((HERE / 'added/recheck_more.json').read_text(encoding='utf8')), 'recheck_more.json')
    run(HERE / 'added/selection.py', STORED / 'export_lists.npz', '--json', out / 'selection.json')
    print('RECHECK_OK results, counts and', re.search(r'MORE_OK (\d+)', text)[1], 'later numbers by separate code; 20 other seeds resolve', new['resolved_smallest'], 'to', new['resolved_largest'], 'changes')


def identical(new, old):
    assert new.read_bytes() == old.read_bytes(), f'{new.name} differs from the stored file'


def same_numbers(new, old, name):
    """Two number files as read from JSON: keys, text and whole numbers must be equal, decimals up to 1e-12. Before Python 3.12, sum() rounds
    the last digit of some decimals differently. Returns the largest difference, relative above 1."""
    if isinstance(old, dict):
        assert isinstance(new, dict) and list(new) == list(old), f'{name}: other keys'
        return max((same_numbers(new[k], old[k], f'{name}/{k}') for k in old), default=0.)
    if isinstance(old, list):
        assert isinstance(new, list) and len(new) == len(old), f'{name}: other length'
        return max((same_numbers(a, b, f'{name}[{i}]') for i, (a, b) in enumerate(zip(new, old))), default=0.)
    d = abs(new - old) / max(1, abs(old)) if type(new) is type(old) is float else 0. if type(new) is type(old) and new == old else math.inf
    assert d <= 1e-12, f'{name}: {new} here, {old} stored'
    return d


def paper(out):
    with scratch(out) as tmp:
        study = workspace(tmp) / 'retrieval_expansion'
        s, x = study / 'stored', study / 'stored/export_lists.npz'
        for n in ('paper_numbers.json', 'paper_tables.json', 'paper_more.json'):
            (study / n).unlink()
        run(study / 'paper_numbers.py', '--results', s / 'results', '--builders', s / 'builders')
        run(study / 'added/paper_tables.py', s, '--tables', out / 'tables')
        run(study / 'added/paper_more.py', s, x)
        worst = 0.
        for n in ('paper_numbers.json', 'paper_tables.json', 'paper_more.json'):
            worst = max(worst, same_numbers(*(json.loads((d / n).read_text(encoding='utf8')) for d in (study, HERE)), n))
            shutil.copyfile(study / n, out / n)
    for t in TABLES:
        identical(out / f'tables/{t}.tex', EXP / f'manuscript/tables_nanobeir/{t}.tex')
    print(f'PAPER_OK 3 number files equal, largest difference {worst:.0e}, and {len(TABLES)} tables byte-identical')


def cards(out):
    audit, folder = STORED / 'audit.tsv', STORED / 'cards'
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(EXP.parent / 'tool/src'))
        from scopecard.card import validate_card
        found = [json.loads(f.read_text(encoding='utf8')) for f in sorted(folder.glob('*.json'))]
        by = {r['dataset']: r for r in rows(audit)}
        for c in found:
            r, e = by.pop(c['benchmark']['name']), c['exclusion']
            assert not validate_card(c) and [e['included'], e['units'], e['documents']['included'], e['documents']['units']] == [int(r[k]) for k in ('queries_nano', 'queries_full', 'docs_nano', 'docs_full')], c['benchmark']['name']
        assert len(found) == 13 and not by
        print('CARDS_OK 13 cards valid, their document and query counts equal the audit (install pyarrow to compare every field and the Markdown files)')
        return
    run(HERE / 'added/cards/nano_cards.py', '--tool', EXP.parent / 'tool/src', '--check', folder, '--audit', audit, expect='CARDS_OK')
    print('CARDS_OK 13 cards valid, JSON and Markdown as the program writes them, every count equal to the audit')


def figures(out):
    with scratch(out) as tmp:
        root = Path(tmp)
        to = root / 'experiments/manuscript/figures'
        to.mkdir(parents=True)
        for n in ('plot_nanobeir.py', 'plot_bands.py', 'plot_ten.py'):
            shutil.copyfile(FIGURES / n, to / n)
        for a in ('experiments/ranking_extension/results/margin_pairs.tsv', 'experiments/ranking_extension/results/coco_joint.tsv', 'experiments/scripts/make_figures.py',
                  'experiments/pilot_decidability.tsv', 'tool/library/benchmarks.json'):
            (root / a).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(EXP.parent / a, root / a)
        shutil.copytree(EXP.parent / 'tool/library/cards', root / 'tool/library/cards')
        run(to / 'plot_nanobeir.py', STORED / 'results')
        run(to / 'plot_bands.py', STORED / 'results/histograms.tsv')
        run(to / 'plot_ten.py')
        drawn = sorted(to.glob('*.pdf'))
        assert [p.name for p in drawn] == ['bands.pdf', 'coco.pdf', 'nanobeir.pdf', 'ten.pdf']
        equal = [p.name for p in drawn if p.read_bytes() == (FIGURES / p.name).read_bytes()]
        (out / 'figures').mkdir(exist_ok=True)
        for p in drawn:
            shutil.copyfile(p, out / 'figures' / p.name)
    print(f'FIGURES_OK 4 figure files drawn, {len(equal)} byte-identical here (other versions of Matplotlib or of its fonts change the bytes)')


def gowalla(out):
    s = GOWALLA / 'stored'
    text = run(GOWALLA / 'added/recheck.py', s / 'analysis', EXP / 'results/gowalla')
    n = [int(v) for v in re.search(r'pair differences recomputed: (\d+)  wrong: (\d+)', text).groups()]
    o = [int(v) for v in re.search(r'outcomes recomputed: (\d+) of (\d+), wrong: (\d+)', text).groups()]
    e = re.search(r'earlier records: (\d+), found again: (\d+), largest difference (\S+)', text).groups()
    w = float(re.search(r'largest residual over 15 pairs: (\S+)', text)[1])
    assert n[0] and o[0] and not n[1] and not o[2] and int(e[0]) - int(e[1]) == 10 and float(e[2]) < 1e-8 and 'BAD' not in text, 'recheck.py found differences'
    print(f'{n[0]} differences and {o[0]} outcomes of pairs recomputed, {e[1]} records of the earlier study found again (all but the ten of its own gate), residual of the mixture {w:.0e}')
    with scratch(out) as tmp:
        exp = Path(tmp) / 'experiments'
        shutil.copytree(EXP / 'scripts', exp / 'scripts', ignore=shutil.ignore_patterns('__pycache__', 'hpc'))
        (exp / 'gowalla_expansion/added').mkdir(parents=True)
        shutil.copyfile(GOWALLA / 'added/paper_more.py', exp / 'gowalla_expansion/added/paper_more.py')
        run(exp / 'gowalla_expansion/added/paper_more.py', s, out / 'tables_gowalla6')
        identical(exp / 'gowalla_expansion/added/paper_numbers.json', GOWALLA / 'added/paper_numbers.json')
    for t in MORE:
        identical(out / f'tables_gowalla6/{t}.tex', EXP / f'manuscript/tables_gowalla6/{t}.tex')
    print(f'GOWALLA6_OK {n[0]} differences and {o[0]} outcomes of 15 pairs recomputed, number file and {len(MORE)} tables byte-identical')


def integrity():
    """The files of the two studies are those listed in SHA256SUMS."""
    root, n = EXP.parent, 0
    for line in (root / 'SHA256SUMS').read_text(encoding='utf8').splitlines():
        h, name = line.split('  ', 1)
        if name.startswith(('experiments/retrieval_expansion/', 'experiments/gowalla_expansion/', 'experiments/manuscript/')):
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == h, name
            n += 1
    assert n, 'no files listed'
    return n


if __name__ == '__main__':
    step, target = sys.argv[1], Path(sys.argv[2]).resolve()
    if target.is_relative_to(EXP):
        raise SystemExit('Choose an output folder outside experiments/.')
    target.mkdir(parents=True, exist_ok=True)
    print(integrity(), 'files equal SHA256SUMS')
    dict(analysis=analysis, recheck=recheck, paper=paper, cards=cards, figures=figures, gowalla=gowalla)[step](target)
