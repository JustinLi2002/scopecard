"""Checks of merge_parts.py on synthetic data; no GPU, no downloads: python -B test_merge_parts.py

Two systems run in three parts on two pretended kinds of GPU, whose vectors differ by a little noise. Every expected value is
recomputed from the vectors.
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_retrieval as T                                                     # hides the GPU, builds the synthetic data
import numpy as np
import pyarrow.parquet as pq
import torch

import analyze
import builders
import collect
import encode
import merge_parts as M
import metrics
import prepare
import systems

ALL = ['bm25', 'mpnet', 'e5-base', 'bge-base']
KINDS = {'mpnet': 'ABA', 'e5-base': 'ABB', 'bge-base': 'A'}
now = dict(kind='A', noise=0.)
locked = dict(merge=collect.merge_shards, load=analyze.load, outranks=analyze.outranks)


def vector(text, kind, noise):
    v = T.fake(text)
    if kind == 'B' and noise:
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(('B' + text).encode()).digest()[:8], 'little'))
        v = v + noise * rng.normal(size=T.DIM) / T.DIM ** 0.5
        v = v / np.linalg.norm(v)
    return v


def embed(model, system, texts, prefix, tokens=None):
    return torch.nn.functional.normalize(torch.tensor(np.stack([vector((prefix or '') + t, now['kind'], now['noise']) for t in texts]), dtype=torch.float32), dim=1)


def quiet(f, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        f(*args)
    return out.getvalue()


def use_locked():
    collect.merge_shards, analyze.load, analyze.outranks = locked['merge'], locked['load'], locked['outranks']


def runs(root, folder, noise, pools=None, which=KINDS):
    """All parts of the systems; each part on its kind of GPU. BM25 is a copy of bge-base, one file per data set as in bm25_run.py."""
    for system, kinds in which.items():
        for k, kind in enumerate(kinds):
            now.update(kind=kind, noise=noise)
            sys.argv = ['encode', '--data', str(root / 'data'), '--out', str(folder), '--system', system, '--part', f'{k}/{len(kinds)}'] + (['--pools', str(pools)] if pools else [])
            quiet(encode.main)
            for f in folder.glob(f'{system}__*__{k:03d}of{len(kinds):03d}.json'):
                f.write_text(json.dumps(dict(json.loads(f.read_text()), device='GPU ' + kind)))
    now.update(kind='A', noise=0.)
    for f in folder.glob('bge-base__*.npz'):
        z = np.load(f)
        for name in {k.split('/')[0] for k in z.files if '/' in k}:
            np.savez(folder / f'bm25__{name}.npz', **{k: z[k] for k in z.files if k.startswith(name + '/')})


def arguments(root, merged, out):
    return dict(data=root / 'data', merged=merged, released=root / 'released', pools=root / 'pools', out=out, builders=out.with_name(out.name + '_builders'), systems=ALL, builder_systems=['bm25', 'mpnet'])


def analysis(root, merged, out):
    """The locked analysis and the added one, as final.sbatch and builders.sbatch call them."""
    use_locked()
    a = arguments(root, merged, out)
    base = ['x', '--data', str(a['data']), '--merged', str(merged), '--released', str(a['released']), '--systems', *ALL]
    sys.argv = [*base, '--pools', str(a['pools']), '--out', str(out)]
    quiet(analyze.main)
    sys.argv = [*base, '--results', str(out), '--out', str(a['builders']), '--builders', *a['builder_systems']]
    quiet(builders.main)


def new_analysis(root, merged, out):
    use_locked()
    a = arguments(root, merged, out)
    sys.argv = ['merge_parts', 'analyze', *(x for k, v in a.items() if k not in ('systems', 'builder_systems') for x in ('--' + k, str(v))), '--systems', *ALL, '--builder-systems', *a['builder_systems']]
    text = quiet(M.main)
    use_locked()
    assert 'MAIN_ANALYSIS_DONE' in text


def expected(root, name, system, noise):
    """For every relevant document, which non-relevant documents are above it and which tie with it up to rounding (copies of the
    same text), straight from the vectors of each part."""
    j = json.loads((root / 'data' / f'{name}.json').read_text(encoding='utf8'))
    z = np.load(root / 'data' / f'{name}.npz')
    in_O = np.unpackbits(z['in_O'], count=int(z['n_docs'])).astype(bool)
    f = pq.ParquetFile(root / 'data' / j['group'] / 'docs.parquet')
    texts = pq.read_table(root / 'data' / j['group'] / 'docs.parquet')['text'].to_pylist()
    part = np.concatenate([np.full(f.metadata.row_group(g).num_rows, g % len(KINDS[system])) for g in range(f.num_row_groups)])
    s = systems.SYSTEMS[system]
    E = {k: np.stack([vector(s['doc'] + t, k, noise) for t in texts]).astype(np.float32) for k in set(KINDS[system])}
    absent, rows = set(z['absent'].tolist()), []
    for q in j['queries'][:j['nano']]:
        rel = [int(d) for d in q['rel']]
        v = {k: vector(s['query'] + q['text'], k, noise).astype(np.float32) for k in E}
        S = {k: E[k] @ v[k] for k in E}
        score = np.choose(part, [S[k] for k in KINDS[system]])                                     # each document in its own part
        free = np.ones(len(texts), bool)
        free[[*rel, *absent] + ([q['own']] if q['own'] >= 0 else [])] = False
        for d in rel:
            t = np.choose(part, [np.full(len(texts), S[k][d]) for k in KINDS[system]])              # the relevant document in that part
            tie = np.abs(score - t) < 1e-6
            rows.append((d, free & (score > t) & ~tie, free & tie))
    return rows, in_O


def main():
    encode.load_model, encode.embed = lambda system, device: None, embed
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        (root / 'hf').mkdir()
        sets, _ = T.snapshots(root / 'hf')
        analyze.DATASETS = builders.analyze.DATASETS = {k: v for k, v in systems.DATASETS.items() if k in sets}
        old, prepare.ROW_GROUP = prepare.ROW_GROUP, 170
        sys.argv = ['prepare', '--hf', str(root / 'hf'), '--out', str(root / 'data'), '--datasets', *sets]
        quiet(prepare.main)
        prepare.ROW_GROUP = old
        runs(root, root / 'runs0', 0., which={'bge-base': 'A'})
        quiet(collect.merge, root / 'runs0', root / 'merged0')
        quiet(collect.pools, root / 'merged0', root / 'pools')
        import released
        for s in KINDS:
            sys.argv = ['released', '--hf', str(root / 'hf'), '--data', str(root / 'data'), '--out', str(root / 'released'), '--system', s, '--datasets', *sets]
            quiet(released.main)
        np.savez(root / 'released/bm25.npz', **dict(np.load(root / 'released/bge-base.npz')))

        # 1. one kind of GPU: the same bits as the locked merge, and the same files from both analyses
        runs(root, root / 'runs1', 0., root / 'pools')
        quiet(collect.merge, root / 'runs1', root / 'locked1')
        text = quiet(M.merge, root / 'runs1', root / 'new1', 1, ALL)
        assert text.count(' merged from 3') == 6 and text.count(' merged from 1') == 6 and 'INCOMPLETE' not in text, text
        for f in (root / 'locked1').glob('*.npz'):
            a, b = np.load(f), np.load(root / 'new1' / f.name)
            more = set(b.files) - set(a.files)
            assert more == (set() if f.stem.split('__')[0] in ('bm25', 'bge-base') else {'thr_parts', 'record_part'}), (f.name, more)
            assert all(a[k].tobytes() == b[k].tobytes() and a[k].dtype == b[k].dtype for k in a.files), f.name
        use_locked()
        analysis(root, root / 'locked1', root / 'results_locked1')
        new_analysis(root, root / 'new1', root / 'results_new1')
        files = 0
        for x, y in (('results_locked1', 'results_new1'), ('results_locked1_builders', 'results_new1_builders')):
            for f in (root / x).iterdir():
                assert f.read_bytes() == (root / y / f.name).read_bytes(), f.name
                files += 1
        assert files == 14, files
        with (root / 'results_new1/routes.tsv').open() as f:
            assert all(r.split('\t')[3] == '0' for r in f.read().splitlines()[1:]), 'both routes should agree without noise'
        with contextlib.redirect_stdout(io.StringIO()) as t:
            assert M.report(root / 'data', root / 'runs1', root / 'new1', root / 'parts1.tsv') == 0
        assert 'PARTS_AGREE' in t.getvalue()
        print('one kind of GPU: 12 merged files with the same bits,', files, 'result files identical to the locked analysis')

        # 2. two kinds of GPU: the locked merge stops as on the cluster, the new one counts every document in its own part
        noise = 0.01
        runs(root, root / 'runs2', noise, root / 'pools')
        use_locked()
        try:
            quiet(collect.merge, root / 'runs2', root / 'locked2')
            raise SystemExit('the locked merge should have stopped')
        except AssertionError as e:
            assert 'Arrays are not equal' in str(e)
            print('two kinds of GPU: the locked merge stops with:', ' | '.join(x.strip() for x in str(e).strip().splitlines()[:4]))
        use_locked()
        quiet(M.merge, root / 'runs2', root / 'new2', 1, ALL)
        flips = ties = 0
        for system in ('mpnet', 'e5-base'):
            for name in sets:
                st = dict(np.load(root / 'new2' / f'{system}__{name}.npz'))
                rows, in_O = expected(root, name, system, noise)
                assert [r[0] for r in rows] == st['pair_doc'].tolist()
                got = np.stack([st['strict_O'] + st['tie_O'], st['strict_U'] + st['tie_U']], 1)
                want, tie = (np.array([[(r[k] & in_O).sum(), (r[k] & ~in_O).sum()] for r in rows]) for k in (1, 2))
                assert (got >= want).all() and (got <= want + tie).all(), (system, name, np.abs(got - want).max())
                ties += int((tie > 0).sum())
                j = json.loads((root / 'data' / f'{name}.json').read_text(encoding='utf8'))
                idrank = np.load(root / 'data' / j['group'] / 'idrank.npy')
                P = metrics.retained_pairs(st, idrank, in_O, [q['gone'] for q in j['queries']])
                rng = np.random.default_rng(4)
                for cols in (np.ones(len(st['record']), bool), rng.random(len(st['record'])) < .3, np.zeros(len(st['record']), bool)):
                    rec = st['record'][cols]
                    direct, open_ = (np.array([rows[m][k][rec] & ~in_O[rec] for m in P['m']]).reshape(len(P['m']), len(rec)) for k in (1, 2))
                    assert not ((M.outranks(st, P, cols, idrank, in_O) != direct) & ~open_).any(), (system, name)
                    flips += int(((metrics.outranks(st, P, cols, idrank, in_O) != direct) & ~open_).sum())
        assert ties < 6, ties
        assert flips > 0, 'the first part\'s scores alone should give some wrong comparisons here'
        new_analysis(root, root / 'new2', root / 'results_new2')
        error = {}
        for label, f in (('own part', M.outranks), ('first part', locked['outranks'])):
            analyze.outranks = f
            D = analyze.load(root / 'data', root / 'new2', root / 'released', ALL)
            error[label] = {r['rule']: r for r in analyze.budget(D, ALL, root / 'pools', draws=2)}['uniform 10000']['max_abs_error']
        use_locked()
        assert error['own part'] < 1e-9 < error['first part'], error                                  # the sample holds every excluded document here
        print('counts equal a direct count in all 6 cases; stored scores against the first part alone:', flips, 'wrong comparisons, largest error of a gap', round(error['first part'], 3), 'points, with the own part 0')

        # 3. the per-query file gives the published tables again
        z = np.load(root / 'results_new2/queries.npz')
        mean = {(s, k): np.mean([100 * z[f'{n}/{s}/ndcg_{k}'].astype(float).mean() for n in sets]) for s in ALL for k in 'ROCF'}
        with (root / 'results_new2/pairs_ndcg.tsv').open() as f:
            head, *body = [l.split('\t') for l in f.read().splitlines()]
        for r in body:
            r = dict(zip(head, r))
            for col, k in (('released', 'R'), ('nano', 'O'), ('nano_queries_full_corpus', 'C'), ('full', 'F')):
                assert abs(float(r[col]) - (mean[r['first'], k] - mean[r['second'], k])) < 1e-3, (r['first'], r['second'], col)
        assert len(body) == 6

        # 4. the report names the GPUs and stops at a part that differs by more than numerical noise
        with contextlib.redirect_stdout(io.StringIO()) as t:
            assert M.report(root / 'data', root / 'runs2', root / 'new2', root / 'parts2.tsv') == 0
        with (root / 'parts2.tsv').open() as f:
            head, *body = [l.split('\t') for l in f.read().splitlines()]
        rows = [dict(zip(head, r)) for r in body]
        assert len(rows) == 6 and {r['gpus'] for r in rows} == {'2 GPU A, 1 GPU B', '1 GPU A, 2 GPU B'}, rows
        assert all(float(r['largest_same_gpu']) == 0 < float(r['median']) < float(r['largest']) for r in rows), rows
        print(t.getvalue().strip())
        runs(root, root / 'runs3', 1., root / 'pools', which={'mpnet': 'AB'})
        quiet(M.merge, root / 'runs3', root / 'new3', 1, ['mpnet'])
        with contextlib.redirect_stdout(io.StringIO()) as t:
            assert M.report(root / 'data', root / 'runs3', root / 'new3', root / 'parts3.tsv') == 3
        assert 'PARTS_DIFFER in 3 of 3' in t.getvalue(), t.getvalue()
        # 5. a missing part is reported, not merged; several processes give the same files as one
        (root / 'runs3' / 'mpnet__scifact__001of002.npz').unlink()
        assert 'INCOMPLETE mpnet NanoSciFact: 1 of 2' in quiet(M.merge, root / 'runs3', root / 'new4', 1, ['mpnet']) and not (root / 'new4/mpnet__NanoSciFact.npz').exists()
        use_locked()
        if '--processes' in sys.argv or sys.platform != 'win32':
            assert quiet(M.merge, root / 'runs2', root / 'new5', 2, ALL) == quiet(M.merge, root / 'runs2', root / 'new6', 1, ALL)
            for f in (root / 'new6').glob('*.npz'):
                a, b = np.load(f), np.load(root / 'new5' / f.name)
                assert a.files == b.files and all(a[k].tobytes() == b[k].tobytes() for k in a.files), f.name
            print('two processes write the same files as one')
    print('MERGE_PARTS_OK')


if __name__ == '__main__':
    main()
