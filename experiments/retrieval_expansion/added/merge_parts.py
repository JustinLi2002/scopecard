"""Merge the parts of a system that ran on different kinds of GPU, then run the locked analysis on the result.

python merge_parts.py merge   --runs RUNS --out MERGED [--jobs 8]
python merge_parts.py report  --data DATA --runs RUNS --merged MERGED --out PARTS_TSV
python merge_parts.py analyze --data DATA --merged MERGED --released RELEASED --pools POOLS --out RESULTS --builders BUILDERS

Every part of a system encodes the queries and their relevant documents again. In half precision two kinds of GPU give slightly
different vectors, so the scores of the relevant documents differ a little between the parts of one system. The locked merge asks
for equal bits there and stops. No count is wrong, because each part compared its documents with the relevant documents' scores of
that same part. Here the counts are added as before. Where the analysis compares a stored document score with a relevant document's
score, the latter comes from the part that scored the document. The locked programs, called from here, do everything else.
"""
import argparse
import contextlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze
import collect
import metrics
import scorer
from systems import SYSTEMS

# Limits for the spread of a relevant document's score (a cosine) over the parts of a system: for the median document and for the
# largest spread. Fixed before any result was read. A part with other weights, tokens or prefixes would move most documents by more.
MEDIAN, LARGEST = 0.005, 0.05
PER_QUERY = ('ndcg_R', 'ndcg_O', 'ndcg_O_binary', 'ndcg_C', 'ndcg_F', 'mrr_R', 'mrr_O', 'mrr_C', 'mrr_F', 'recall_R', 'recall_O', 'recall_C',
             'recall_F', 'recall100_O', 'recall100_C', 'a', 'b')
locked_merge, locked_outranks, locked_load = scorer.merge_shards, metrics.outranks, analyze.load


def merge_shards(parts):
    """The locked merge with the first part's scores of the relevant documents. Those of all parts are kept next to them."""
    out = locked_merge([dict(p, thr=parts[0]['thr']) for p in parts])
    if len(parts) > 1:
        out['thr_parts'] = np.stack([p['thr'] for p in parts], 1)                                   # relevant documents x parts
        if 'record_s' in out:                                      # a part holds NaN for the documents of the other parts
            out['record_part'] = np.stack([~np.isnan(p['record_s']).any(0) for p in parts]).argmax(0).astype(np.int16)
    return out


def outranks(state, P, cols, idrank, in_O):
    """metrics.outranks, but every listed document meets the relevant documents' scores of its own part. cols is a mask."""
    if 'thr_parts' not in state:
        return locked_outranks(state, P, cols, idrank, in_O)
    part = state['record_part'][cols]
    out = np.zeros((len(P['m']), len(part)), dtype=bool)
    for k in np.unique(part):
        out[:, part == k] = locked_outranks(dict(state, thr=state['thr_parts'][:, k]), P, cols & (state['record_part'] == k), idrank, in_O)
    return out


class Files:
    """The run files of one system, for collect.merge, which only asks a folder for its *.npz files."""
    def __init__(self, runs, system):
        self.runs, self.system = runs, system

    def glob(self, pattern):
        return self.runs.glob(f'{self.system}__{pattern}')


def merge_system(runs, out, system):
    collect.merge_shards = merge_shards
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        collect.merge(Files(runs, system), out)
    return text.getvalue()


def merge(runs, out, jobs, systems):
    size = {s: sum(p.stat().st_size for p in runs.glob(f'{s}__*.npz')) for s in systems}
    order = sorted(systems, key=lambda s: -size[s])                                                  # the longest work first
    if jobs == 1:
        texts = {s: merge_system(runs, out, s) for s in order}
    else:
        with ProcessPoolExecutor(jobs) as pool:
            texts = dict(zip(order, pool.map(merge_system, [runs] * len(order), [out] * len(order), order)))
    print(''.join(texts[s] for s in systems), end='')


def report(data, runs, merged, out):
    """How far the scores of the relevant documents differ between the parts of a system, within and between kinds of GPU."""
    rows, bad = [], 0
    for f in sorted(merged.glob('*.npz')):
        system, name = f.stem.split('__')
        with np.load(f) as z:
            if 'thr_parts' not in z.files:
                continue
            T = z['thr_parts'].astype(np.float64)
        n = T.shape[1]
        group = json.loads((data / f'{name}.json').read_text(encoding='utf8'))['group']
        kinds = np.array([json.loads((runs / f'{system}__{group}__{k:03d}of{n:03d}.json').read_text(encoding='utf8'))['device'] for k in range(n)])
        spread = lambda X: X.max(1) - X.min(1)
        same = max(float(spread(T[:, kinds == g]).max()) for g in set(kinds))
        s = spread(T)
        ok = np.median(s) <= MEDIAN and s.max() <= LARGEST
        bad += not ok
        rows.append(dict(system=system, dataset=name, parts=n, gpus=', '.join(f'{(kinds == g).sum()} {g}' for g in sorted(set(kinds))), relevant=len(T),
                         largest_same_gpu=same, median=float(np.median(s)), p99=float(np.quantile(s, 0.99)), largest=float(s.max()), within_limits=int(ok)))
    analyze.write(out, rows)
    print('system parts gpus: largest spread on one kind of GPU, median and largest over all parts')
    for system in dict.fromkeys(r['system'] for r in rows):
        R = [r for r in rows if r['system'] == system]
        print(system, max(r['parts'] for r in R), '; '.join(dict.fromkeys(r['gpus'] for r in R)) + ':', *(f'{max(r[k] for r in R):.2g}' for k in ('largest_same_gpu', 'median', 'largest')))
    print(f'PARTS_AGREE within the limits {MEDIAN} (median) and {LARGEST} (largest)' if not bad else f'PARTS_DIFFER in {bad} of {len(rows)} merged files: no analysis')
    return bad


def routes(D, systems):
    """nDCG@10 of the Nano queries on the full corpus by two routes: ranks from counts, each in its own part, and top lists merged
    over the parts by score. The second mixes scores of different GPUs. The analysis uses the first for these queries."""
    out = []
    for name, d in D.items():
        for s in systems:
            c, t = d['rows'][s]['ndcg_C'], d['rows'][s]['ndcg_F'][:d['n_nano']]
            out.append(dict(dataset=name, system=s, queries=len(c), differ=int((np.abs(c - t) > 1e-6).sum()), counts=100 * float(c.mean()), lists=100 * float(t.mean()),
                            lists_minus_counts=100 * float((t - c).mean())))
    return out


def run(a):
    import builders
    kept = {}

    def load(*args):                                                                     # the added analysis reads the same runs again
        if not kept:
            kept.update(locked_load(*args))
        return kept

    analyze.load, analyze.outranks = load, outranks
    common = ['--data', str(a.data), '--merged', str(a.merged), '--released', str(a.released), '--systems', *a.systems]
    sys.argv = ['analyze.py', *common, '--pools', str(a.pools), '--out', str(a.out)]
    analyze.main()
    analyze.write(a.out / 'routes.tsv', routes(kept, a.systems))
    np.savez_compressed(a.out / 'queries.npz', **{f'{n}/{s}/{k}': np.asarray(d['rows'][s][k], dtype=np.int32 if k in 'ab' else np.float32)
                                                  for n, d in kept.items() for s in a.systems for k in PER_QUERY})
    print('MAIN_ANALYSIS_DONE', flush=True)
    sys.argv = ['builders.py', *common, '--results', str(a.out), '--out', str(a.builders)] + (['--builders', *a.builder_systems] if a.builder_systems else [])
    builders.main()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for cmd, names in (('merge', ('runs', 'out')), ('report', ('data', 'runs', 'merged', 'out')), ('analyze', ('data', 'merged', 'released', 'pools', 'out', 'builders'))):
        p = sub.add_parser(cmd)
        for x in names:
            p.add_argument('--' + x, type=Path, required=True)
        p.add_argument('--systems', nargs='*', default=list(SYSTEMS))
        if cmd == 'merge':
            p.add_argument('--jobs', type=int, default=1)
        if cmd == 'analyze':
            p.add_argument('--builder-systems', nargs='*')
    a = ap.parse_args()
    if a.cmd == 'merge':
        merge(a.runs, a.out, a.jobs, a.systems)
    elif a.cmd == 'report':
        sys.exit(1 if report(a.data, a.runs, a.merged, a.out) else 0)
    else:
        run(a)


if __name__ == '__main__':
    main()
