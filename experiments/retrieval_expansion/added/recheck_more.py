"""Second computation of the numbers in paper_more.json, from the stored tables, the per-query scores and the exported lists. Shares no code with paper_more.py.

python recheck_more.py RESULTS EXPORT.npz
Prints every comparison and MORE_OK, or stops at the first difference. Also repeats the simultaneous intervals of the documents with other random seeds and
writes recheck_more.json (how many of the 120 changes stay resolved).
"""
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

results, export = map(Path, sys.argv[1:3])
P = json.loads((Path(__file__).resolve().parents[1] / 'paper_more.json').read_text(encoding='utf8'))
S = {r['system']: {k: float(v) for k, v in r.items() if k != 'system'} for r in csv.DictReader((results / 'systems.tsv').open(encoding='utf8'), delimiter='\t')}
pairs = {frozenset((r['first'], r['second'])): r for r in csv.DictReader((results / 'pairs_ndcg.tsv').open(encoding='utf8'), delimiter='\t')}
names, checked = list(S), 0


def same(label, here, there, tol=5e-3):
    global checked
    assert abs(float(here) - float(there)) <= tol, (label, here, there)
    checked += 1
    print(f'{label:58s} {float(here):10.4f}  ok')


# gaps: from the four means of each system only
R, O, C, F = ({s: S[s][k] for s in names} for k in ('released', 'nano', 'nano_queries_full_corpus', 'full'))
wide = {}
for a, b in combinations(names, 2):
    lead, trail = (a, b) if O[a] >= O[b] else (b, a)
    wide[frozenset((a, b))] = (C[lead] - C[trail]) - (O[lead] - O[trail])
bm = [v for k, v in wide.items() if 'bm25' in k]
rest = [abs(v) for k, v in wide.items() if 'bm25' not in k]
hit = {k for k, r in pairs.items() if r['doc_resolved'] == '1'}
for label, here, key in (('BM25 leads: smallest growth', min(bm), 'smallest'), ('BM25 leads: largest growth', max(bm), 'largest'), ('BM25 leads: median', np.median(bm), 'median'), ('BM25 leads resolved', sum('bm25' in k for k in hit), 'resolved')):
    same(label, here, P['pairs']['bm25'][key])
same('other pairs: median change', np.median(rest), P['pairs']['other']['median'])
same('other pairs: resolved', sum('bm25' not in k for k in hit), P['pairs']['other']['resolved'])
same('pairs with gte-large, not BM25: resolved', sum('bm25' not in k and 'gte-large' in k for k in hit), P['pairs']['gte_large']['resolved'])
same('pairs with neither: resolved', sum('bm25' not in k and 'gte-large' not in k for k in hit), P['pairs']['rest']['resolved'])
same('order of the means changes, O to C', sum((O[a] - O[b]) * (C[a] - C[b]) < 0 for a, b in combinations(names, 2)), P['order']['documents'])
flips = [abs(R[a] - R[b]) for a, b in combinations(names, 2) if (R[a] - R[b]) * (F[a] - F[b]) < 0]
same('largest released lead that is lost on all of BEIR', max(flips), P['order']['largest_flipped_on_nano'])
for t, key in ((.5, '0_5'), (1, '1'), (2, '2')):
    switch = lambda X, a, b: (X[a] - X[b] >= t, X[b] - X[a] >= t)
    same(f'pairs whose decision differs at {t} points', sum(switch(R, a, b) != switch(F, a, b) for a, b in combinations(names, 2)), P['decisions_by_pair'][key]['released_full'])
loss = np.array([O[s] - C[s] for s in names])
kept = np.array([S[s]['top10_kept'] for s in names])
order = np.sort(loss)
same('smallest loss', order[0], P['loss']['smallest']); same('largest loss', order[-1], P['loss']['largest']); same('second largest loss', order[-2], P['loss']['second_largest'])
r = lambda x, y: float(((x - x.mean()) * (y - y.mean())).sum() / np.sqrt(((x - x.mean()) ** 2).sum() * ((y - y.mean()) ** 2).sum()))
same('correlation of loss and kept share', r(kept, loss), P['kept_and_loss']['pearson'])
o14 = np.array([s not in ('bm25', 'gte-large') for s in names])
same('the same without BM25 and gte-large', r(kept[o14], loss[o14]), P['kept_and_loss']['pearson_other14'])
share = [float(q['query_random_share']) for q in pairs.values()]
same('random query sets: median share', np.median(share), P['queries']['random_share_median']); same('random query sets: pairs below 5%', sum(x < .05 for x in share), P['queries']['below_5'])

# selection: walk through every list document by document
Z = np.load(export)
for name, key in (('NanoMSMARCO', 'msmarco'), ('NanoFiQA2018', 'fiqa'), ('NanoQuoraRetrieval', 'quora')):
    p, cover = P['selection'][key], {}
    for s in names:
        best = Z[f'{name}/{s}/best_rank']
        cover[s] = np.mean([0 < x <= 500 for x in best.tolist()])
    same(f'{key}: unjudged documents', len(best), p['unjudged'])
    others = max(v for s, v in cover.items() if s not in ('gte-large', 'bm25'))
    for label, here, k in (('gte-large top 500', cover['gte-large'], 'gte_500'), ('BM25 top 500', cover['bm25'], 'bm25_500'), ('next best system', others, 'next_500')):
        same(f'{key}: covered by {label}', here, p[k])
    n = 1000
    keep, judged = (np.unpackbits(Z[f'{name}/gte-large/{k}'], axis=1)[:, :n].astype(bool) for k in ('kept', 'judged'))
    length = Z[f'{name}/gte-large/length']
    bins, per_query = np.zeros((10, 2)), []
    for q in range(len(length)):
        rank = inside = 0
        for i in range(int(length[q])):
            if judged[q, i]:
                continue
            bins[rank // 100] += (keep[q, i], 1)
            inside += bool(keep[q, i]) and rank < 500
            rank += 1
        per_query.append(inside)
    part = bins[:, 0] / bins[:, 1]
    same(f'{key}: kept share, ranks 1 to 500', bins[:5, 0].sum() / bins[:5, 1].sum(), p['kept_1_500'])
    same(f'{key}: kept share, ranks 501 to 1,000', bins[5:, 0].sum() / bins[5:, 1].sum(), p['kept_501_1000'])
    same(f'{key}: smallest share of a hundred ranks', part[:5].min(), p['kept_first_smallest']); same(f'{key}: largest', part[:5].max(), p['kept_first_largest'])
    same(f'{key}: kept per query, smallest', min(per_query), p['per_query_smallest'], 0); same(f'{key}: kept per query, largest', max(per_query), p['per_query_largest'], 0)
g, b = Z['NanoMSMARCO/gte-large/best_rank'], Z['NanoMSMARCO/bm25/best_rank']
out = ~((g > 0) & (g <= 500))
same('msmarco: outside the top 500 of gte-large', out.sum(), P['selection']['msmarco']['outside_500'], 0)
same('msmarco: of these in the top 100 of BM25', (out & (b > 0) & (b <= 100)).sum(), P['selection']['msmarco']['outside_500_in_bm25_100'], 0)
print('MORE_OK', checked, 'numbers')

# the primary family again with other seeds: studentised maximum over 120 contrasts, queries resampled within collections
z = np.load(results / 'queries.npz')
sets = sorted({k.split('/')[0] for k in z.files})
D = [100 * np.stack([z[f'{d}/{s}/ndcg_C'].astype(float) - z[f'{d}/{s}/ndcg_O'] for s in names], 1) for d in sets]
i, j = np.array(list(combinations(range(len(names)), 2))).T
D = [d[:, i] - d[:, j] for d in D]
est, counts, lost = np.mean([d.mean(0) for d in D], 0), [], {}
reference = {k: r['doc_resolved'] == '1' for k, r in pairs.items()}
DRAWS, SEEDS = 10_000, range(1, 21)
for seed in SEEDS:
    rng, B = np.random.default_rng(seed), np.zeros((DRAWS, len(i)))
    for d in D:
        w = rng.multinomial(len(d), np.full(len(d), 1 / len(d)), size=len(B)) / len(d)
        B += w @ d / len(D)
    se = B.std(0, ddof=1)
    crit = np.quantile((np.abs(B - est) / se).max(1), .95)
    now = np.abs(est) > crit * se
    counts.append(int(now.sum()))
    for k, (a, b) in enumerate(zip(i, j)):
        pair = frozenset((names[a], names[b]))
        if now[k] != reference[pair]:
            lost[tuple(sorted(pair))] = lost.get(tuple(sorted(pair)), 0) + 1
print('resolved with 20 other seeds:', sorted(counts), '| pairs that differ from the main run:', lost)
note = dict(seeds=len(SEEDS), draws=DRAWS, resolved_smallest=min(counts), resolved_largest=max(counts), pairs_that_differ=len(lost), times_different={' and '.join(k): v for k, v in lost.items()})
Path(__file__).with_suffix('.json').write_text(json.dumps(note, indent=1) + '\n', encoding='utf8', newline='\n')
