"""Prespecified analysis of the NanoBEIR study (RETRIEVAL_EXPANSION_DESIGN.md, Sections 5 and 6).

python analyze.py --data DATA --merged MERGED --released RELEASED --pools POOLS --out RESULTS
Scores are in points (nDCG@10 x 100). System values are unweighted means of the dataset means.
"""
import argparse
import csv
import json
from itertools import combinations
from math import erfc
from pathlib import Path

import numpy as np

from metrics import all_metrics, nano_metrics, ndcg_from, outranks, retained_pairs
from systems import DATASETS, POOL_BUILDERS, SYSTEMS

DRAWS, SEED = 10_000, 20261222
BANDS = 8                                     # floor(8 / r): retained ranks 1, 2, 3-4, 5-8, 9+
DELTAS = (0.5, 1.0, 2.0)


def load(data, merged, released, systems):
    """Per dataset and system, values per query. R: NanoBEIR as released. O, C: Nano queries on the retained documents and on
    the full corpus under BEIR's rules. F: all test queries on the full corpus."""
    out = {}
    for name in DATASETS:
        files = {s: merged / f'{s}__{name}.npz' for s in systems}
        if not all(f.exists() for f in files.values()):
            print('incomplete:', name, [s for s, f in files.items() if not f.exists()])
            continue
        j = json.loads((data / f'{name}.json').read_text(encoding='utf8'))
        z = np.load(data / f'{name}.npz')
        in_O = np.unpackbits(z['in_O'], count=int(z['n_docs'])).astype(bool)
        idrank = np.load(data / j['group'] / 'idrank.npy')
        rel = [{int(d): float(g) for d, g in q['rel'].items()} for q in j['queries']]
        gone = [q['gone'] for q in j['queries']]
        rows = {}
        for s, f in files.items():
            st = dict(np.load(f))
            nano = nano_metrics(st, idrank, in_O, gone)
            binary = nano_metrics(dict(st, grade=np.ones_like(st['grade'])), idrank, in_O, [[1] * len(x) for x in gone])
            full = all_metrics(st, rel, idrank, gone)
            R = np.load(released / f'{s}.npz')
            rows[s] = dict(state=st, pairs=retained_pairs(st, idrank, in_O, gone), open_ties=sum(r['open_tie'] for r in full), **{f'{k}_R': R[f'{name}/{k}'] for k in ('ndcg', 'mrr', 'recall')}, **{k: np.array([r[k] for r in nano], dtype=float) for k in ('ndcg_O', 'ndcg_C', 'mrr_O', 'mrr_C', 'recall_O', 'recall_C', 'recall100_O', 'recall100_C', 'rr_O', 'rr_C', 'a', 'b')},
                           ndcg_O_binary=np.array([r['ndcg_O'] for r in binary]), ndcg_F=np.array([r['ndcg'] for r in full]),
                           mrr_F=np.array([r['mrr'] for r in full]), recall_F=np.array([r['recall'] for r in full]))
        gaps = {s: np.abs(r['ndcg_C'] - r['ndcg_F'][:j['nano']]) for s, r in rows.items()}       # two routes to the same number
        out[name] = dict(two_routes=dict(differ=int(sum((g > 1e-6).sum() for g in gaps.values())), of=int(sum(map(len, gaps.values()))), largest=float(max(g.max() for g in gaps.values()))), rows=rows, in_O=in_O, idrank=idrank, sample=z['sample'], n_docs=int(z['n_corpus']), n_nano=j['nano'], n_all=len(rel))
    return out


def matrix(D, key, systems):
    """List over datasets of systems x queries arrays, in points."""
    return [100 * np.stack([d['rows'][s][key] for s in systems]) for d in D.values()]


def balanced(M):
    return np.mean([m.mean(1) for m in M], axis=0)


def boot(M, draws=DRAWS, seed=SEED):
    """Bootstrap of balanced means, resampling queries within datasets. Systems share the draws. draws x systems."""
    rng = np.random.default_rng(seed)
    out = np.zeros((draws, M[0].shape[0]))
    for m in M:
        n = m.shape[1]
        w = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n          # draws x queries
        out += w @ m.T
    return out / len(M)


def simultaneous(est, reps):
    """Max-|t| intervals over all columns. A contrast that does not vary keeps its point estimate."""
    sd = reps.std(0, ddof=1)
    live = sd > 1e-12
    t = np.abs(reps[:, live] - est[live]) / sd[live]
    crit = float(np.quantile(t.max(1), 0.95)) if live.any() else 0.
    half = np.where(live, crit * sd, 0.)
    return est - half, est + half, crit


STAGES = dict(R='released', O='nano', C='nano_queries_full_corpus', F='full')


def pairs(D, systems, key='ndcg', draws=DRAWS):
    """Gaps for every pair at each stage, with the protocol effect (R to O), document effect (O to C) and query effect (C to F)."""
    some = next(iter(D.values()))['rows'][systems[0]]
    M = {w: matrix(D, f'{key}_{w}', systems) for w in STAGES if f'{key}_{w}' in some}       # recall@100 exists for O and C only
    P = list(combinations(range(len(systems)), 2))
    i, j = np.array(P).T
    mean = {w: balanced(m) for w, m in M.items()}
    gap = {w: m[i] - m[j] for w, m in mean.items()}
    reps = {w: (lambda r: r[:, i] - r[:, j])(boot(M[w], draws)) for w in M if w != 'F'}     # same seed: same resampled queries
    ci = {w: simultaneous(gap[w], r) for w, r in reps.items()}
    doc = simultaneous(gap['C'] - gap['O'], reps['C'] - reps['O'])
    cols = {STAGES[w]: g for w, g in gap.items()}
    if 'R' in M:
        pro = simultaneous(gap['O'] - gap['R'], reps['O'] - reps['R'])
        cols.update(protocol_effect=gap['O'] - gap['R'], protocol_lo=pro[0], protocol_hi=pro[1])
        if f'{key}_O_binary' in some:                                             # its two parts: text and candidates, then grades
            b = balanced(matrix(D, f'{key}_O_binary', systems))
            cols.update(text_effect=b[i] - b[j] - gap['R'], grade_effect=gap['O'] - (b[i] - b[j]))
    cols.update(document_effect=gap['C'] - gap['O'], doc_lo=doc[0], doc_hi=doc[1], doc_resolved=((doc[0] > 0) | (doc[1] < 0)).astype(int),
                nano_lo=ci['O'][0], nano_hi=ci['O'][1], fullcorpus_lo=ci['C'][0], fullcorpus_hi=ci['C'][1],
                order_change=(((ci['O'][0] > 0) & (ci['C'][1] < 0)) | ((ci['O'][1] < 0) & (ci['C'][0] > 0))).astype(int))
    if 'F' in M:                 # both query sets are fixed, so the query effect is exact; its size is compared with random query subsets
        rng, ref, dq = np.random.default_rng(SEED + 1), np.zeros((draws, len(P))), gap['F'] - gap['C']
        for m, d in zip(M['F'], D.values()):
            for k in range(0, draws, 500):
                pick = rng.random((min(500, draws - k), m.shape[1])).argpartition(d['n_nano'] - 1, axis=1)[:, :d['n_nano']]
                sub = m[:, pick].mean(2)                                       # systems x draws
                ref[k:k + pick.shape[0]] += (sub[i] - sub[j]).T / len(M['F'])
        cols.update(query_effect=dq, query_random_share=(np.abs(ref - gap['F']) >= np.abs(dq)).mean(0))
    rows = [dict(first=systems[a], second=systems[b], **{c: v[k].item() for c, v in cols.items()}) for k, (a, b) in enumerate(P)]
    return rows, {STAGES[w]: dict(zip(systems, m.tolist())) for w, m in mean.items()}, doc[2]


def decisions(rows, scores):
    """Minimum-gain decisions over ordered pairs, and the system picked as best."""
    out = []
    for delta in DELTAS:
        for start in ('released', 'nano'):
            for ref in ('nano_queries_full_corpus', 'full'):
                t = [(s * r[start], s * r[ref]) for r in rows for s in (1, -1)]
                out.append(dict(min_gain=delta, decided_on=start, reference=ref, ordered_pairs=len(t), switch_on_both=sum(a >= delta and b >= delta for a, b in t),
                                switch_on_nano_only=sum(a >= delta > b for a, b in t), switch_on_reference_only=sum(b >= delta > a for a, b in t)))
    best = {k: max(v, key=v.get) for k, v in scores.items()}
    full = scores['full']
    return out, dict(best=best, regret_full_points={k: full[best['full']] - full[best[k]] for k in ('released', 'nano')},
                     opposite_order={k: sum(r[k] * r['full'] < 0 for r in rows) for k in ('released', 'nano')},
                     largest_opposite_gap={k: max((abs(r[k]) for r in rows if r[k] * r['full'] < 0), default=0) for k in ('released', 'nano')})


def ends(a, b, bands=BANDS):
    """Sharp bounds on the mean of 1/(1+a+b) when a and b are known only as separate histograms within retained-rank bands."""
    a, b = a.astype(int), b.astype(int)
    g = bands // (1 + a) if bands else np.zeros_like(a)
    lo = hi = 0.
    for v in np.unique(g):
        x, y = np.sort(a[g == v]), np.sort(b[g == v])
        hi += (1 / (1 + x + y)).sum()
        lo += (1 / (1 + x + y[::-1])).sum()
    return lo / len(a), hi / len(a)


def histograms(D, systems):
    """Winner and direction of change for mean reciprocal rank over the 649 equally weighted Nano queries."""
    A = {s: np.concatenate([d['rows'][s]['a'] for d in D.values()]) for s in systems}
    B = {s: np.concatenate([d['rows'][s]['b'] for d in D.values()]) for s in systems}
    out = []
    for k in (0, 2, 4, 8, 16, 32, 64):
        E = {s: ends(A[s], B[s], k) for s in systems}
        win = direction = 0
        for s, t in combinations(systems, 2):
            d = (1 / (1 + A[s])).mean() - (1 / (1 + A[t])).mean()
            p, q = (s, t) if d > 0 else (t, s)
            d = abs(d)
            L, H = E[p][0] - E[q][1], E[p][1] - E[q][0]
            win += L > 1e-12
            direction += L > 1e-12 and (L > d + 1e-12 or H < d - 1e-12)
        out.append(dict(bands_floor=k, pairs=len(systems) * (len(systems) - 1) // 2, winner=int(win), winner_and_direction=int(direction)))
    return out


def budget(D, systems, pools, draws=200):
    """Error in the full-corpus gap (Nano queries) when an expensive system scores only part of the corpus.

    One reduced corpus per dataset, shared by its queries and by all systems: O plus the listed documents."""
    names = [s for s in systems if s not in POOL_BUILDERS]
    i, j = np.array(list(combinations(range(len(names)), 2))).T
    rules = ['nano only'] + [f'{p} {k}' for p in ('bm25', 'both') for k in (100, 1000)]
    sizes = (100, 1000, 10_000)
    est = {r: np.zeros(len(names)) for r in rules + [r + ' + SDM' for r in rules]}
    uni = {m: np.zeros((draws, len(names))) for m in sizes}
    docs, true = dict.fromkeys([*est, *sizes], 0), np.zeros(len(names))
    for n, (name, d) in enumerate(D.items()):
        in_O, idrank, N_U = d['in_O'], d['idrank'], d['n_docs'] - int(d['in_O'].sum())
        lists = np.load(pools / f'{name}.npz')
        record = d['rows'][names[0]]['state']['record']
        fit = np.isin(record, d['sample'])                                       # the uniform sample of excluded documents
        col = {r: np.isin(record, lists[r.replace(' ', '_')]) if r != 'nano only' else np.zeros(len(record), bool) for r in rules}
        for r, c in col.items():
            docs[r] += int((c & ~in_O[record]).sum() + in_O.sum())
            docs[r + ' + SDM'] += int(((c | fit) & ~in_O[record]).sum() + in_O.sum())
        rng, pick = np.random.default_rng([SEED + 2, n]), {}
        for m in sizes:
            size = min(m, int(fit.sum()))
            W = np.zeros((int(fit.sum()), draws), dtype=np.float32)
            for t in range(draws):
                W[rng.choice(len(W), size, replace=False), t] = 1
            pick[m] = W * (N_U / max(size, 1))
            docs[m] += int(in_O.sum()) + size
        for k, s in enumerate(names):
            st = d['rows'][s]['state']
            np.testing.assert_array_equal(st['record'], record)
            P = d['rows'][s]['pairs']
            true[k] += 100 * d['rows'][s]['ndcg_C'].mean() / len(D)
            for r, c in col.items():
                seen = outranks(st, P, c, idrank, in_O).sum(1)
                est[r][k] += 100 * ndcg_from(P, seen).mean() / len(D)
                unseen = N_U - int((c & ~in_O[record]).sum())
                est[r + ' + SDM'][k] += 100 * ndcg_from(P, seen + modelled(st, P, fit & ~c, unseen)).mean() / len(D)
            B = outranks(st, P, fit, idrank, in_O).astype(np.float32)
            for m in sizes:
                X = B @ pick[m]
                uni[m][:, k] += [100 * ndcg_from(P, X[:, t]).mean() / len(D) for t in range(draws)]
    total, gap = sum(d['n_docs'] for d in D.values()), true[i] - true[j]
    out = [row(r, docs[r], total, e[i] - e[j], gap) for r, e in est.items()]
    return out + [row(f'uniform {m}', docs[m], total, e[:, i] - e[:, j], gap) for m, e in uni.items()]


def modelled(st, P, fit, unseen):
    """Expected number of unseen documents above each relevant one under a normal score model.

    Follows Dinzinger et al. (ICTIR 2026): per query, a normal fitted to the scores of random non-relevant documents.
    The expected counts are added to the ranks, and the metric is computed from the expected ranks."""
    if not unseen or fit.sum() < 2:
        return np.zeros(len(P['q']))
    Z = np.where(np.isfinite(st['record_s'][:, fit]), st['record_s'][:, fit], np.nan)
    mu, sd = np.nanmean(Z, 1), np.nanstd(Z, 1, ddof=1)
    x = (st['thr'][P['m']] - mu[P['q']]) / sd[P['q']]
    return unseen * np.array([0.5 * erfc(v / 2 ** 0.5) for v in x])


def coverage(D, systems, scores):
    """Per system: the share of its own top non-relevant documents on the full corpus that O keeps, and its scores."""
    out = []
    for s in systems:
        r = dict(system=s, **{k: v[s] for k, v in scores.items()})
        for k in (10, 100):
            v = []
            for d in D.values():
                st = d['rows'][s]['state']
                keep = []
                for q in range(d['n_nano']):
                    top = st['top_i'][q][np.isfinite(st['top_s'][q])]
                    top = top[~np.isin(top, st['pair_doc'][st['pair_q'] == q])][:k]
                    keep.append(d['in_O'][top].mean())
                v.append(np.mean(keep))
            r[f'top{k}_kept'] = float(np.mean(v))
        out.append(r)
    return out


def row(rule, docs, total, est, true):
    est = np.atleast_2d(est)
    e = np.abs(est - true)
    decide = ((est >= 1) == (true >= 1)) & ((-est >= 1) == (-true >= 1))
    return dict(rule=rule, documents_encoded=int(docs), share_of_corpus=docs / total, median_abs_error=float(np.median(e)),
                p90_abs_error=float(np.quantile(e, 0.9)), max_abs_error=float(e.max(1).mean()), decisions_agree=float(decide.mean()))


def write(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows([{k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def main():
    ap = argparse.ArgumentParser()
    for x in ('data', 'merged', 'released', 'pools', 'out'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--systems', nargs='*', default=list(SYSTEMS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    D = load(a.data, a.merged, a.released, a.systems)
    rows, scores, crit = pairs(D, a.systems)
    dec, best = decisions(rows, scores)
    write(a.out / 'pairs_ndcg.tsv', rows)
    write(a.out / 'decisions.tsv', dec)
    write(a.out / 'histograms.tsv', histograms(D, a.systems))
    write(a.out / 'systems.tsv', coverage(D, a.systems, scores))
    for key in ('mrr', 'recall', 'recall100'):
        write(a.out / f'pairs_{key}.tsv', pairs(D, a.systems, key)[0])
    write(a.out / 'budget.tsv', budget(D, a.systems, a.pools))
    per = [dict(dataset=n, system=s, released=100 * d['rows'][s]['ndcg_R'].mean(), nano_binary=100 * d['rows'][s]['ndcg_O_binary'].mean(), nano=100 * d['rows'][s]['ndcg_O'].mean(),
                nano_queries_full_corpus=100 * d['rows'][s]['ndcg_C'].mean(), full=100 * d['rows'][s]['ndcg_F'].mean()) for n, d in D.items() for s in a.systems]
    write(a.out / 'systems_by_dataset.tsv', per)
    summary = dict(datasets=list(D), systems=a.systems, scores=scores, simultaneous_critical_value=crit, resolved_document_effects=sum(r['doc_resolved'] for r in rows),
                   order_changes=sum(r['order_change'] for r in rows), pairs=len(rows), **best,
                   counts_against_top_lists={n: d['two_routes'] for n, d in D.items()},
                   queries_with_open_ties={s: n for s in a.systems if SYSTEMS[s]['kind'] == 'dense' and (n := sum(d['rows'][s]['open_ties'] for d in D.values()))})
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'scores'}, indent=1))


if __name__ == '__main__':
    main()
