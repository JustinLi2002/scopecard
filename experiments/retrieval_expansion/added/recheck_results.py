"""Independent check of the NanoBEIR results from the per-query values alone. Written on 2026-12-25 before the results were fetched.

python -B -P -X utf8 recheck_results.py RESULTS [--draws 4000]
Reads RESULTS/queries.npz and recomputes, with its own code, the system means, all gaps and effects, the simultaneous intervals (other seed), the decisions,
the best systems, the histogram counts and the counts behind them. Prints the largest difference to each table.
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('results', type=Path)
ap.add_argument('--draws', type=int, default=4000)
a = ap.parse_args()
R = a.results
Z = np.load(R / 'queries.npz')
V = {tuple(k.split('/')): Z[k] for k in Z.files}
sets, systems = list(dict.fromkeys(k[0] for k in V)), list(dict.fromkeys(k[1] for k in V))
P = list(combinations(systems, 2))
table = lambda n: list(csv.DictReader((R / n).open(encoding='utf8', newline=''), delimiter='\t'))
summary = json.loads((R / 'summary.json').read_text(encoding='utf8'))
bad = 0


def say(what, value, limit):
    global bad
    ok = value <= limit
    bad += not ok
    print(('ok   ' if ok else 'DIFF ') + what, value)


stage = dict(released='R', nano='O', nano_queries_full_corpus='C', full='F')
print(len(sets), 'data sets,', len(systems), 'systems,', sum(len(V[n, systems[0], 'ndcg_O']) for n in sets), 'Nano queries,', sum(len(V[n, systems[0], 'ndcg_F']) for n in sets), 'queries in all')
for metric in ('ndcg', 'mrr', 'recall'):
    mean = {(s, w): float(np.mean([100 * V[n, s, f'{metric}_{w}'].astype(np.float64).mean() for n in sets])) for s in systems for w in 'ROCF'}
    rows = {(r['first'], r['second']): r for r in table(f'pairs_{metric}.tsv')}
    assert list(rows) == P
    for c, w in stage.items():
        say(f'{metric}: gaps, {c}', max(abs(mean[s, w] - mean[t, w] - float(rows[s, t][c])) for s, t in P), 2e-4)
    if metric != 'ndcg':
        continue
    say('system means in summary.json', max(abs(mean[s, w] - summary['scores'][c][s]) for s in systems for c, w in stage.items()), 1e-5)
    for name, x, y in (('document_effect', 'O', 'C'), ('protocol_effect', 'R', 'O'), ('query_effect', 'C', 'F')):
        say(name, max(abs((mean[s, y] - mean[t, y]) - (mean[s, x] - mean[t, x]) - float(rows[s, t][name])) for s, t in P), 2e-4)
    # intervals: resample the queries of each data set, all systems together
    g = np.random.default_rng(1)
    for name, x, y, key in (('document effect', 'O', 'C', 'doc'), ('protocol effect', 'R', 'O', 'protocol')):
        boot = np.zeros((a.draws, len(systems)))
        for n in sets:
            D = np.stack([100 * (V[n, s, f'ndcg_{y}'].astype(np.float64) - V[n, s, f'ndcg_{x}']) for s in systems])
            q = D.shape[1]
            boot += np.stack([D[:, g.integers(q, size=q)].mean(1) for _ in range(a.draws)]) / len(sets)
        d = np.stack([boot[:, systems.index(s)] - boot[:, systems.index(t)] for s, t in P])
        e = np.array([(mean[s, y] - mean[t, y]) - (mean[s, x] - mean[t, x]) for s, t in P])
        sd = d.std(1, ddof=1)
        live = sd > 1e-9                                   # a contrast that does not vary keeps its point estimate, as in analyze.py
        c = np.quantile((np.abs(d - e[:, None])[live] / sd[live, None]).max(0), .95)
        mine = np.abs(e) > np.maximum(c * sd, 1e-9)
        lo, hi = (np.array([float(rows[p][f'{key}_{z}']) for p in P]) for z in ('lo', 'hi'))
        his = (lo > 0) | (hi < 0)
        close = live & (np.abs(np.abs(e) / np.where(live, sd, 1) - c) < .15 * c)
        print(f'     {name}: critical value {c:.3f}, resolved {mine.sum()} here, {his.sum()} in the table')
        say(f'{name}: half width, largest relative difference', float(np.max(np.abs(c * sd[live] / ((hi - lo)[live] / 2) - 1))), .08)
        say(f'{name}: pairs that differ in being resolved and are not borderline', int(((mine != his) & ~close).sum()), 0)
    # decisions and choices
    for r in table('decisions.tsv'):
        m, x, y = float(r['min_gain']), stage[r['decided_on']], stage[r['reference']]
        o = [(mean[s, x] - mean[t, x], mean[s, y] - mean[t, y]) for p in P for s, t in (p, p[::-1])]
        got = [len(o), sum(u >= m and v >= m for u, v in o), sum(u >= m > v for u, v in o), sum(v >= m > u for u, v in o)]
        say(f"decisions at {m} on {r['decided_on']} against {r['reference']}: {got}", sum(abs(p - int(r[k])) for p, k in zip(got, ('ordered_pairs', 'switch_on_both', 'switch_on_nano_only', 'switch_on_reference_only'))), 0)
    for c, w in stage.items():
        best = max(systems, key=lambda s: mean[s, w])
        say(f'best on {c}: {best} {mean[best, w]:.2f}', int(best != summary['best'][c]), 0)
    print('     order at each stage:')
    for c, w in stage.items():
        print(f'       {c:26s}', ' '.join(f'{s}:{mean[s, w]:.1f}' for s in sorted(systems, key=lambda s: -mean[s, w])))
# counts: a from O, b from U; the histograms' bands and sharp bounds, by brute force over sorted pairings
A, B = ({s: np.concatenate([V[n, s, k] for n in sets]).astype(np.int64) for s in systems} for k in 'ab')
band = lambda a: np.digitize(a + 1, [2, 3, 5, 9])          # ranks 1, 2, 3-4, 5-8, 9+
E = {}
for s in systems:
    lo = hi = 0.
    for v in range(5):
        x, y = np.sort(A[s][band(A[s]) == v]), np.sort(B[s][band(A[s]) == v])
        hi, lo = hi + np.sum(1 / (1. + x + y)), lo + np.sum(1 / (1. + x + y[::-1]))
    E[s] = lo / len(A[s]), hi / len(A[s])
    true = np.mean(1 / (1. + A[s] + B[s]))
    assert E[s][0] - 1e-12 <= true <= E[s][1] + 1e-12
win = both = 0
for s, t in P:
    d = np.mean(1 / (1. + A[s])) - np.mean(1 / (1. + A[t]))
    p, q = (s, t) if d > 0 else (t, s)
    L, H = E[p][0] - E[q][1], E[p][1] - E[q][0]
    win += L > 1e-12
    both += L > 1e-12 and (L > abs(d) + 1e-12 or H < abs(d) - 1e-12)
r = next(r for r in table('histograms.tsv') if r['bands_floor'] == '8')
say(f'five bands: {win} winners, {both} with the direction of change, of {len(P)}', abs(win - int(r['winner'])) + abs(both - int(r['winner_and_direction'])), 0)
routes = table('routes.tsv')
print('     counts against merged top lists: queries that differ', sum(int(r['differ']) for r in routes), 'of', sum(int(r['queries']) for r in routes), '; largest change of a system-by-data-set mean', max(abs(float(r['lists_minus_counts'])) for r in routes))
m = {s: np.mean([float(r['lists_minus_counts']) for r in routes if r['system'] == s]) for s in systems}
print('     largest change of a system mean', max(m.values(), key=abs), 'of a gap', max(abs(m[s] - m[t]) for s, t in P))
print('RECHECK_OK' if not bad else f'RECHECK: {bad} differences')
