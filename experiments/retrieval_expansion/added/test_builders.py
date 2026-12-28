"""Tests of builders.py: against plain loops, and with a planted selection by two of five systems."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_path  # noqa: F401
import analyze
import builders as B

rng = np.random.default_rng(3)
SYS, WHO, nq, N, K = ['bm25', 'x', 'gte-large', 'y', 'z'], ['bm25', 'gte-large'], 12, 6000, 1000
D = {}
for name in ('one', 'two'):
    rel = [sorted(rng.choice(N, 3, replace=False)) for _ in range(nq)]
    base, rows, tops = rng.normal(size=(nq, N)), {}, {}
    for s in SYS:
        S = base + rng.normal(size=(nq, N)) * 1.5
        for q, r in enumerate(rel):
            S[q, r] += 3
        order = np.argsort(-S, axis=1)
        st = dict(top_i=order[:, :K], top_s=np.take_along_axis(S, order[:, :K], 1), pair_q=np.repeat(np.arange(nq), 3), pair_doc=np.concatenate(rel))
        st['top_s'][0, -5:] = -np.inf                                   # padding, as for a short corpus
        rows[s], tops[s] = dict(state=st, S=S), order
    judged = {int(d) for r in rel for d in r}
    plan = {int(d) for s in WHO for q in range(nq) for d in [d for d in tops[s][q] if d not in rel[q]][:50]}
    in_O = np.zeros(N, bool)
    in_O[list(judged | plan)] = True
    for s in SYS:                                                        # nDCG@10 on O and on the full corpus, by sorting
        for w, mask in (('O', in_O), ('C', np.ones(N, bool))):
            v = []
            for q in range(nq):
                o = [d for d in tops[s][q] if mask[d]][:10]
                v.append(sum(1 / np.log2(i + 2) for i, d in enumerate(o) if d in rel[q]) / sum(1 / np.log2(i + 2) for i in range(3)))
            rows[s][f'ndcg_{w}'] = np.array(v)
    D[name] = dict(rows=rows, in_O=in_O, n_nano=nq, rel=rel, judged=judged, plan=plan)

for r in B.kept(D, SYS):                                                # plain loops
    d = D[r['dataset']]
    st, v = d['rows'][r['system']]['state'], []
    for q in range(nq):
        t = [x for x, s in zip(st['top_i'][q], st['top_s'][q]) if np.isfinite(s) and x not in d['rel'][q]][:r['depth']]
        v.append(sum(bool(d['in_O'][x]) for x in t) / len(t))
    assert abs(r['kept'] - sum(v) / nq) < 1e-12
    if r['system'] in WHO and r['depth'] <= 50:
        assert r['kept'] == 1, r
rules = B.rule(D, WHO)
for r in rules:
    d = D[r['dataset']]
    P = set()
    for s in (WHO if r['lists'] == 'both' else [r['lists']]):
        st = d['rows'][s]['state']
        for q in range(nq):
            P |= {int(x) for x in [x for x, v in zip(st['top_i'][q], st['top_s'][q]) if np.isfinite(v) and x not in d['rel'][q]][:r['depth']]}
    P -= d['judged']
    R = {int(x) for x in np.flatnonzero(d['in_O'])} - d['judged']
    assert (r['retained'], r['pool']) == (len(R), len(P)) and abs(r['jaccard'] - len(R & P) / len(R | P)) < 1e-12 and abs(r['covers_retained'] - len(R & P) / len(R)) < 1e-12
best = max(rules, key=lambda r: r['jaccard'])
assert (best['lists'], best['depth'], best['jaccard']) == ('both', 50, 1.)          # the planted rule is found
rows, c = B.contrast(D, SYS, WHO, draws=4000)
drop = {s: 100 * np.mean([(d['rows'][s]['ndcg_C'] - d['rows'][s]['ndcg_O']).mean() for d in D.values()]) for s in SYS}
assert all(abs(r['change'] - drop[r['system']]) < 1e-9 for r in rows)
assert abs(c['builders']['estimate'] - ((drop['bm25'] + drop['gte-large']) / 2 - (drop['x'] + drop['y'] + drop['z']) / 3)) < 1e-9
assert abs(c['bm25']['estimate'] - (drop['bm25'] - (drop['x'] + drop['y'] + drop['z']) / 3)) < 1e-9
assert c['builders']['lo'] < c['builders']['estimate'] < c['builders']['hi']
w = np.random.default_rng(1)                                               # the interval against an independent bootstrap
diff = [np.array([(d['rows']['bm25'][k] + d['rows']['gte-large'][k]) / 2 - (d['rows']['x'][k] + d['rows']['y'][k] + d['rows']['z'][k]) / 3 for k in ('ndcg_C', 'ndcg_O')]) for d in D.values()]
own = [100 * np.mean([(x[0] - x[1])[w.integers(0, nq, nq)].mean() for x in diff]) for _ in range(4000)]
assert np.abs(np.quantile(own, (.025, .975)) - [c['builders']['lo'], c['builders']['hi']]).max() < .25 * (c['builders']['hi'] - c['builders']['lo'])
pairs = [dict(first=a, second=b, doc_resolved=str(int(a == 'bm25')), order_change='0', document_effect=str(-1. if a == 'bm25' else .5)) for i, a in enumerate(SYS) for b in SYS[i + 1:]]
s = B.split(pairs, WHO)
assert {k: (v['pairs'], v['resolved'], v['median']) for k, v in s.items()} == {'0': (3, 0, .5), '1': (6, 3, .75), '2': (1, 1, 1.)}, s
print('ok: kept shares and rule against loops, planted rule found, contrast', {k: round(v, 2) for k, v in c['builders'].items()}, 'changes', {k: round(v, 2) for k, v in drop.items()})
