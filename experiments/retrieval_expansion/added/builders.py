"""Added analysis (design, Section 11, entry 3). NanoBEIR's negatives were chosen with BM25 and gte-large, and both are among our 16 systems.

python builders.py --data DATA --merged MERGED --released RELEASED --results RESULTS --out OUT
Uses the locked programs for loading, metrics and resampling. Writes kept.tsv, rule.tsv, changes.tsv and builders.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze
from systems import SYSTEMS

BUILDERS = ('bm25', 'gte-large')
DEPTHS = (10, 20, 50, 100, 200, 500, 1000)


def nonrelevant(st, q):
    """The stored top documents of a Nano query on the full corpus, best first, without those judged relevant for it."""
    top = st['top_i'][q][np.isfinite(st['top_s'][q])]
    return top[~np.isin(top, st['pair_doc'][st['pair_q'] == q])]


def kept(D, systems):
    """Share of a system's own top k non-relevant documents that O keeps: mean over the queries of a dataset."""
    out = []
    for n, d in D.items():
        for s in systems:
            tops = [nonrelevant(d['rows'][s]['state'], q) for q in range(d['n_nano'])]
            out += [dict(dataset=n, system=s, depth=k, kept=float(np.mean([d['in_O'][t[:k]].mean() for t in tops]))) for k in DEPTHS]
    return out


def rule(D, builders):
    """O without the judged documents against the union, over the Nano queries, of the builders' top k documents."""
    out = []
    for n, d in D.items():
        some = d['rows'][builders[0]]['state']
        judged = np.unique(some['pair_doc'])
        R = np.setdiff1d(np.flatnonzero(d['in_O']), judged)
        for label, use in [*((b, [b]) for b in builders), ('both', list(builders))]:
            tops = [nonrelevant(d['rows'][s]['state'], q) for s in use for q in range(d['n_nano'])]
            for k in DEPTHS:
                P = np.setdiff1d(np.concatenate([t[:k] for t in tops]), judged)
                both = len(np.intersect1d(R, P, assume_unique=True))
                out.append(dict(dataset=n, lists=label, depth=k, retained=len(R), pool=len(P), covers_retained=both / len(R), pool_kept=both / len(P), jaccard=both / (len(R) + len(P) - both)))
    return out


def contrast(D, systems, builders, before='O', after='C', draws=analyze.DRAWS):
    """Change in nDCG@10 per system, and the builders' change minus that of the other systems, with 95% bootstrap intervals."""
    M = {w: analyze.matrix(D, f'ndcg_{w}', systems) for w in (before, after)}
    change = analyze.balanced(M[after]) - analyze.balanced(M[before])
    reps = None
    if all(x.shape == y.shape for x, y in zip(*M.values())):                      # the same queries at both stages: paired resampling
        reps = analyze.boot(M[after], draws) - analyze.boot(M[before], draws)
    g = np.isin(systems, builders)
    W = {'builders': np.where(g, 1 / g.sum(), -1 / (~g).sum()), **{b: np.where(np.array(systems) == b, 1., np.where(g, 0., -1 / (~g).sum())) for b in builders}}
    span = lambda x: dict(zip(('lo', 'hi'), np.quantile(x, (.025, .975)).tolist())) if reps is not None else {}
    rows = [dict(system=s, change=float(change[i]), **(span(reps[:, i]) if reps is not None else {})) for i, s in enumerate(systems)]
    return rows, {k: dict(estimate=float(w @ change), **(span(reps @ w) if reps is not None else {})) for k, w in W.items()}


def split(pairs, builders):
    """The primary family by the number of builders in a pair."""
    out = {}
    for r in pairs:
        t = out.setdefault(str(sum(r[x] in builders for x in ('first', 'second'))), dict(pairs=0, resolved=0, order_changes=0, sizes=[]))
        t['pairs'] += 1
        t['resolved'] += int(r['doc_resolved'])
        t['order_changes'] += int(r['order_change'])
        t['sizes'].append(abs(float(r['document_effect'])))
    return {k: dict(median=float(np.median(v.pop('sizes'))), **v) for k, v in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser()
    for x in ('data', 'merged', 'released', 'results', 'out'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--systems', nargs='*', default=list(SYSTEMS))
    ap.add_argument('--builders', nargs='*', default=list(BUILDERS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    D = analyze.load(a.data, a.merged, a.released, a.systems)
    assert len(D) == len(analyze.DATASETS), list(D)
    analyze.write(a.out / 'kept.tsv', kept(D, a.systems))
    rules = rule(D, a.builders)
    analyze.write(a.out / 'rule.tsv', rules)
    rows, c = contrast(D, a.systems, a.builders)
    analyze.write(a.out / 'changes.tsv', rows)
    with (a.results / 'pairs_ndcg.tsv').open(encoding='utf8', newline='') as f:
        pairs = list(csv.DictReader(f, delimiter='\t'))
    mean = {(l, k): float(np.mean([r['jaccard'] for r in rules if (r['lists'], r['depth']) == (l, k)])) for l, k in {(r['lists'], r['depth']) for r in rules}}
    best = max(sorted(mean), key=mean.get)
    out = dict(builders=a.builders, contrast=c, contrast_released_to_full=contrast(D, a.systems, a.builders, 'R', 'F')[1], pairs_by_builders=split(pairs, a.builders),
               best_rule=dict(lists=best[0], depth=int(best[1]), mean_jaccard=mean[best]))
    (a.out / 'builders.json').write_text(json.dumps(out, indent=1), encoding='utf8', newline='\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
