"""End-to-end checks on synthetic snapshots in the real file formats; no downloads, no models.

python -B test_retrieval.py
"""
import functools
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'        # synthetic checks run on the CPU only

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import collect
import encode
import metrics
import prepare
import systems

DIM = 24


@functools.lru_cache(maxsize=None)
def fake(text):
    """Deterministic unit vector per text. Texts sharing a topic word are close; duplicates tie exactly."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little'))
    v = rng.normal(size=DIM) * 0.6
    for w in text.split():
        if w.startswith('topic'):
            v += 2 * np.random.default_rng(int(w[5:])).normal(size=DIM)
    return v / np.linalg.norm(v)


def fake_embed(model, system, texts, prefix, tokens=None):
    return torch.nn.functional.normalize(torch.tensor(np.stack([fake((prefix or '') + t) for t in texts]), dtype=torch.float32), dim=1)


def write(folder, sub, cols):
    (folder / sub).mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), folder / sub / 'train-00000.parquet')


def snapshots(root):
    rng = np.random.default_rng(3)
    sets = {'NanoSciFact': 'scifact', 'NanoFEVER': 'fever', 'NanoClimateFEVER': 'climate-fever'}
    wiki = [(f'w{i}', f'T{i}' if i % 3 else '', f'body {i} topic{i % 40}') for i in range(3000)]
    wiki[10] = ('w10', 'T10', 'body dup topic5')
    wiki[11] = ('w11', 'T10', 'body dup topic5')                      # duplicate text: exact ties
    docs = {'scifact': [(str(i), f'Title {i}', f'fact {i} topic{i % 25}') for i in range(1200)] + [('5', 'Title 5', 'later text of a repeated id topic3')], 'fever': wiki,
            'climate-fever': wiki[:2900] + [(f'x{i}', '', f'extra {i} topic{i % 40}') for i in range(100)]}      # 100 documents differ each way
    truth = {}
    for nano, beir in sets.items():
        D = docs[beir]
        h = root / f'BeIR__{beir}'
        write(h, 'corpus', dict(_id=[d[0] for d in D], title=[d[1] for d in D], text=[d[2] for d in D]))
        Q = [(f'q{i}', f'question {i} topic{rng.integers(40)}') for i in range(60)]
        for i in range(0, 60, 3):                                     # as in ArguAna, the query is itself a document of the corpus
            Q[i] = (D[7 * i + 6][0], D[7 * i + 6][2])
        Q[1] = ('q1', 'it is')                                        # stopwords only: BM25 has nothing to match
        write(h, 'queries', dict(_id=[q[0] for q in Q], title=[''] * 60, text=[q[1] for q in Q]))
        rel = {}
        for q, text in Q:
            near = [i for i, d in enumerate(D) if d[2].split()[-1] == text.split()[-1]]       # same topic: these can reach the top 10
            for d in sorted({*rng.choice(len(D), rng.integers(1, 6), replace=False), *rng.choice(near, min(8, len(near)), replace=False)} if near else rng.choice(len(D), 3, replace=False)):
                if D[d][0] == q:
                    continue
                rel.setdefault(q, {})[D[d][0]] = int(rng.integers(0, 3))          # grade 0 is judged non-relevant
        for q in [q for q, _ in Q if any(rel.get(q, {}).values())][1:50:3]:
            rel[q]['not in the corpus'] = 2                               # BEIR keeps such judgements in the ideal
        rel['q58'] = {'also missing': 1}                                  # nothing can be found: BEIR scores 0
        rel.setdefault(Q[3][0], {})[Q[3][0]] = 1                           # judged relevant, but never returned
        split = systems.DATASETS[nano][1]
        (root / f'BeIR__{beir}-qrels').mkdir()
        (root / f'BeIR__{beir}-qrels' / f'{split}.tsv').write_text('query-id\tcorpus-id\tscore\n' + ''.join(f'{q}\t{d}\t{s}\n' for q in rel for d, s in rel[q].items()))
        withrel = [q for q, _ in Q if any(s > 0 for s in rel.get(q, {}).values())]
        ids = {d[0] for d in D}
        nq = [q for q in withrel if any(s > 0 and d in ids and d != q for d, s in rel[q].items())][:12]
        keep = {d for q in nq for d, s in rel[q].items() if s > 0 and d in ids} | {D[i][0] for i in rng.choice(len(D), 150, replace=False)} | {q for q in nq[::2] if not q.startswith('q')}
        n = root / f'zeta-alpha-ai__{nano}'
        text = dict((d[0], prepare.join(d[1], d[2]) if nano == 'NanoFEVER' else d[2]) for d in D)      # two of three releases drop the titles
        write(n, 'corpus', dict(_id=sorted(keep), text=[text[d] for d in sorted(keep)]))
        write(n, 'queries', dict(_id=nq, text=[dict(Q)[q] for q in nq]))
        pairs = [(q, d) for q in nq for d, s in rel[q].items() if s > 0 and d in ids]
        write(n, 'qrels', {'query-id': [p[0] for p in pairs], 'corpus-id': [p[1] for p in pairs]})
        truth[nano] = dict(Q=dict(Q), rel=rel, nano=nq, keep=keep, withrel=withrel, released={d: text[d] for d in keep}, ids=ids)
    return sets, truth


def brute(texts, ids, qtext, rel, cand, own=None):
    """Independent reference: sort every candidate but the query's own document, larger id first on ties, linear gains."""
    E = np.stack([fake(systems.SYSTEMS['e5-base']['doc'] + t) for t in texts]).astype(np.float32)
    q = fake(systems.SYSTEMS['e5-base']['query'] + qtext).astype(np.float32)
    s = E @ q
    idx = [i for i in cand if ids[i] != own]
    order = sorted(idx, key=lambda i: (-s[i], [-b for b in ids[i].encode('utf8')] + [0]))
    pos, gain = {}, 0
    for r, i in enumerate(order, 1):
        if ids[i] in rel:
            pos[i] = r
    rels = sorted(rel.values(), reverse=True)                      # judgements without a document in the corpus count here
    dcg = sum(rel[ids[i]] / np.log2(p + 1) for i, p in pos.items() if p <= 10)
    idcg = sum(g / np.log2(k + 2) for k, g in enumerate(rels[:10]))
    return (dcg / idcg if idcg else 0.), pos, order, s


def main():
    encode.load_model = lambda system, device: None
    encode.embed = fake_embed
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        hf = root / 'hf'
        hf.mkdir()
        sets, truth = snapshots(hf)
        old = prepare.ROW_GROUP
        prepare.ROW_GROUP = 170
        sys.argv = ['prepare', '--hf', str(hf), '--out', str(root / 'data'), '--datasets', *sets]
        prepare.main()
        prepare.ROW_GROUP = old
        audit = [dict(zip(*[l.split('\t') for l in x])) for x in [((root / 'data/audit.tsv').read_text().splitlines()[0], y) for y in (root / 'data/audit.tsv').read_text().splitlines()[1:]]]
        assert {a['group'] for a in audit} == {'scifact', 'fever-wiki'}, 'FEVER and Climate-FEVER should share one store'
        assert [(a['duplicate_ids'], a['docs_full']) for a in audit if a['group'] == 'scifact'] == [('1', '1200')], 'repeated id not merged'
        store = pq.read_table(root / 'data/scifact/docs.parquet').to_pylist()
        assert [r['text'] for r in store if r['id'] == '5'] == ['Title 5 later text of a repeated id topic3'] and store[5]['id'] == '5'
        assert all(a['relevant_outside_O'] == '0' and a['nano_docs_missing'] == '0' and a['nano_qrels_equal'] == '12' for a in audit), audit
        rows = {a['dataset']: a for a in audit}
        assert {n: rows[n]['docs_full'] for n in ('NanoFEVER', 'NanoClimateFEVER')} == {'NanoFEVER': '3000', 'NanoClimateFEVER': '3000'}
        assert pq.ParquetFile(root / 'data/fever-wiki/docs.parquet').metadata.num_rows == 3100
        for name, beir in sets.items():
            own = [q for q in truth[name]['nano'] if not q.startswith('q')]
            assert int(rows[name]['own_doc_in_full']) == len(own) > 0 and int(rows[name]['own_doc_in_O']) == sum(q in truth[name]['keep'] for q in own) > 0
            assert int(rows[name]['own_doc_all_queries']) == sum(not q.startswith('q') for q in truth[name]['withrel']) and rows[name]['own_doc_judged_relevant'] == '1'
            pos = [(q, d) for q in truth[name]['withrel'] for d, g in truth[name]['rel'][q].items() if g > 0 and d not in truth[name]['ids']]
            assert int(rows[name]['judged_not_in_corpus']) == len(pos) > 3 and rows[name]['queries_nothing_to_find'] == '1'
        assert rows['NanoFEVER']['nano_text_title_kept'] == rows['NanoFEVER']['docs_nano'] == str(len(truth['NanoFEVER']['keep']))
        assert rows['NanoSciFact']['nano_text_without_title'] == rows['NanoSciFact']['titles_in_O'] == rows['NanoSciFact']['docs_nano'] and rows['NanoSciFact']['nano_text_title_kept'] == '0'
        two = ['NanoFEVER', 'NanoClimateFEVER']                              # --strict: right sizes pass, a wrong one stops the job
        sizes = {rows[n]['beir']: (int(rows[n]['docs_full']), int(rows[n]['queries_full'])) for n in two}
        for wrong in (0, 1):
            prepare.SIZES = dict(sizes, fever=(sizes['fever'][0] + wrong, sizes['fever'][1]))
            sys.argv = ['prepare', '--hf', str(hf), '--out', str(root / f'strict{wrong}'), '--datasets', *two, '--strict']
            try:
                prepare.main()
                assert not wrong, 'a wrong size went through'
            except SystemExit as e:
                assert wrong and 'NanoFEVER' in str(e) and 'NanoClimateFEVER' not in str(e), e
        # two passes: build pools from the first, then score with pools
        for pools in (None, root / 'pools'):
            runs = root / ('runs2' if pools else 'runs')
            for system in ('mpnet', 'e5-base', 'bge-base'):
                for k in range(3):
                    argv = ['encode', '--data', str(root / 'data'), '--out', str(runs), '--system', system, '--part', f'{k}/3', '--every', '2']
                    if pools:
                        argv += ['--pools', str(pools)]
                    sys.argv = argv
                    if k == 1 and pools:                      # interrupt after a checkpoint, then resume
                        real, calls = encode.save, []

                        def stop(path, states, extra):
                            real(path, states, extra)
                            calls.append(path)
                            if len(calls) == 1 and '.ckpt' in str(path):
                                raise KeyboardInterrupt
                        encode.save = stop
                        try:
                            encode.main()
                        except KeyboardInterrupt:
                            pass
                        encode.save = real
                    encode.main()
            collect.merge(runs, root / ('merged2' if pools else 'merged'))
            if pools is None:
                for name in sets:                                 # a stand-in for BM25 in the pool step
                    z = np.load(root / 'merged' / f'bge-base__{name}.npz')
                    np.savez(root / 'merged' / f'bm25__{name}.npz', **{k: z[k] for k in z.files})
                collect.pools(root / 'merged', root / 'pools')
        assert list(encode.shards(root / 'data', ['fever-wiki', 'scifact'], 9, 40)) == [('fever-wiki', 9, 19)], 'small corpora use fewer shards'
        for name, beir in sets.items():
            t = truth[name]
            j = json.loads((root / 'data' / f'{name}.json').read_text(encoding='utf8'))
            z = np.load(root / 'data' / f'{name}.npz')
            in_O = np.unpackbits(z['in_O'], count=int(z['n_docs'])).astype(bool)
            store = pq.read_table(root / 'data' / j['group'] / 'docs.parquet')
            ids, texts = store['id'].to_pylist(), store['text'].to_pylist()
            idrank = np.load(root / 'data' / j['group'] / 'idrank.npy')
            here = [i for i, d in enumerate(ids) if d in t['ids']]                 # this data set's own corpus within the shared store
            assert {ids[i] for i in np.flatnonzero(in_O)} == t['keep'] and int(z['n_corpus']) == len(here)
            assert sorted(set(range(len(ids))) - set(here)) == z['absent'].tolist() and len(z['absent']) == (100 if beir != 'scifact' else 0)
            assert all((x['own'] == -1 and x['id'] not in t['ids']) or ids[x['own']] == x['id'] for x in j['queries'])
            gone = [x['gone'] for x in j['queries']]
            st = np.load(root / 'merged2' / f'e5-base__{name}.npz')
            got = metrics.nano_metrics(st, idrank, in_O, gone)
            pool = np.load(root / 'pools' / f'{name}.npz')
            O = np.flatnonzero(in_O)
            P = metrics.retained_pairs(st, idrank, in_O, gone)
            np.testing.assert_allclose(metrics.ndcg_from(P), [r['ndcg_O'] for r in got], rtol=0, atol=1e-12)
            restricted = {k: metrics.ndcg_from(P, metrics.outranks(st, P, np.isin(st['record'], pool[k]), idrank, in_O).sum(1)) for k in pool.files}
            assert set(pool['bm25_100']) == set(pool['both_100']) < set(pool['both_1000']), 'BM25 stands in for bge-base here'
            changed = foreign = 0
            for i, q in enumerate(t['nano']):
                rel = {d: g for d, g in t['rel'][q].items() if g > 0}
                vO, pO, _, _ = brute(texts, ids, t['Q'][q], rel, O, q)
                vC, pC, order, s = brute(texts, ids, t['Q'][q], rel, here, q)
                changed += brute(texts, ids, t['Q'][q], rel, here)[1] != pC                   # does the query's own document matter here?
                foreign += brute(texts, ids, t['Q'][q], rel, range(len(ids)), q)[1] != pC     # do documents of the other corpus?
                assert abs(got[i]['ndcg_O'] - vO) < 1e-9 and abs(got[i]['ndcg_C'] - vC) < 1e-9, (name, q, got[i], vO, vC)
                assert abs(got[i]['rr_C'] - 1 / min(pC.values())) < 1e-12 and abs(got[i]['rr_O'] - 1 / min(pO.values())) < 1e-12
                for where, pos in (('O', pO), ('C', pC)):
                    for key, cut in (('recall', 10), ('recall100', 100)):
                        assert abs(got[i][f'{key}_{where}'] - sum(x <= cut for x in pos.values()) / len(rel)) < 1e-12
                nonrel = [x for x in order[:min(pC.values()) - 1] if ids[x] not in rel]
                assert got[i]['a'] == sum(in_O[x] for x in nonrel) and got[i]['b'] == sum(not in_O[x] for x in nonrel)
                for k in pool.files:
                    vP, _, _, _ = brute(texts, ids, t['Q'][q], rel, np.union1d(O, pool[k]), q)
                    assert abs(restricted[k][i] - vP) < 1e-9, (name, q, k, restricted[k][i], vP)
                top = order[:1000]
                np.testing.assert_allclose(np.sort(s[top])[::-1], np.sort(st['top_s'][i][np.isfinite(st['top_s'][i])])[::-1][:len(top)], rtol=0, atol=1e-6)
                assert np.array_equal(st['record'], np.union1d(z['sample'], pool['both_1000'])) and not in_O[z['sample']].any()
                w = np.array([ids[x] == q for x in st['record']])
                np.testing.assert_allclose(st['record_s'][i][~w], s[st['record'][~w]], rtol=0, atol=1e-6)
                assert np.isneginf(st['record_s'][i][w]).all()
            assert changed and (foreign or beir == 'scifact'), 'the test should contain queries for which these rules matter'
            allm = metrics.all_metrics(st, [{int(d): g for d, g in x['rel'].items()} for x in j['queries']], idrank, gone)
            assert [x['id'] for x in j['queries']] == t['nano'] + [q for q in t['withrel'] if q not in t['nano']]
            found = []
            for i, x in enumerate(j['queries']):
                rel = {d: g for d, g in t['rel'][x['id']].items() if g > 0}
                v, pos, _, _ = brute(texts, ids, t['Q'][x['id']], rel, here, x['id'])
                assert abs(allm[i]['ndcg'] - v) < 1e-9 and abs(allm[i]['recall'] - sum(p <= 10 for p in pos.values()) / len(rel)) < 1e-12, (name, x['id'], allm[i], v)
                assert v == 0 or x['id'] != 'q58'
                found.append((v > 0, v > 0 and bool(x['gone'])))
            assert np.sum(found, 0)[0] > 10 and np.sum(found, 0)[1] > 2 and any(r['ndcg_C'] > 0 and len(g) for r, g in zip(got, gone)), ('too few scores above zero to test anything', np.sum(found, 0))
            print(name, 'queries above zero, and of these with judgements outside the corpus:', np.sum(found, 0).tolist())
            print(name, 'ok:', len(got), 'Nano queries on O, full corpus and', len(pool.files), 'pools;', len(allm), 'queries on the full corpus;', changed, 'own and', foreign, 'foreign documents matter')
        released_check(root, hf, sets, truth)
        bm25_check(root, sets, truth)
        analysis_check(root, sets)
        gate_check(root)
    print('all checks passed')


def released_check(root, hf, sets, truth):
    """released.py against a direct sort of the released text: smaller id first on ties, own documents kept, binary gains."""
    import released
    for system in ('mpnet', 'e5-base', 'bge-base'):
        sys.argv = ['released', '--hf', str(hf), '--data', str(root / 'data'), '--out', str(root / 'released'), '--system', system, '--datasets', *sets]
        released.main()
    z = np.load(root / 'released/e5-base.npz')
    np.savez(root / 'released/bm25.npz', **dict(np.load(root / 'released/bge-base.npz')))
    for name in sets:
        t = truth[name]
        E = {d: fake(systems.SYSTEMS['e5-base']['doc'] + x).astype(np.float32) for d, x in t['released'].items()}
        for i, q in enumerate(t['nano']):
            v = fake(systems.SYSTEMS['e5-base']['query'] + t['Q'][q]).astype(np.float32)
            order = sorted(E, key=lambda d: (-(E[d] @ v), d))[:10]
            rel = {d for d, g in t['rel'][q].items() if g > 0 and d in t['ids']}
            want = sum(1 / np.log2(r + 2) for r, d in enumerate(order) if d in rel) / sum(1 / np.log2(r + 2) for r in range(min(10, len(rel))))
            assert abs(z[f'{name}/ndcg'][i] - want) < 1e-9, (name, q)
            assert abs(z[f'{name}/recall'][i] - len(rel & set(order)) / len(rel)) < 1e-12
            assert abs(z[f'{name}/mrr'][i] - max([1 / (r + 1) for r, d in enumerate(order) if d in rel], default=0)) < 1e-12
    print('released ok: 3 systems,', len(sets), 'datasets')


def analysis_check(root, sets):
    """The prespecified analysis on the synthetic runs, plus brute-force checks of its parts."""
    import analyze
    from itertools import permutations, product
    from math import erfc
    names = {k: v for k, v in systems.DATASETS.items() if k in sets}
    analyze.DATASETS = names
    for name in sets:                                              # BM25 stand-in, as in the pool step
        z = np.load(root / 'merged2' / f'bge-base__{name}.npz')
        np.savez(root / 'merged2' / f'bm25__{name}.npz', **{k: z[k] for k in z.files})
    use = ['bm25', 'mpnet', 'e5-base', 'bge-base']
    sys.argv = ['analyze', '--data', str(root / 'data'), '--merged', str(root / 'merged2'), '--released', str(root / 'released'), '--pools', str(root / 'pools'),
                '--out', str(root / 'results'), '--systems', *use]
    analyze.main()
    D = analyze.load(root / 'data', root / 'merged2', root / 'released', use)
    assert all(d['two_routes']['differ'] == 0 for d in D.values()), {n: d['two_routes'] for n, d in D.items()}
    rows, scores, _ = analyze.pairs(D, use)
    manual = {s: np.mean([100 * d['rows'][s]['ndcg_C'].mean() for d in D.values()]) for s in use}
    for r in rows:
        assert abs(r['nano_queries_full_corpus'] - (manual[r['first']] - manual[r['second']])) < 1e-9
        assert abs(r['document_effect'] - (r['nano_queries_full_corpus'] - r['nano'])) < 1e-9
        assert abs(r['released'] + r['protocol_effect'] + r['document_effect'] + r['query_effect'] - r['full']) < 1e-9
        assert abs(r['text_effect'] + r['grade_effect'] - r['protocol_effect']) < 1e-9
        if {r['first'], r['second']} == {'bm25', 'bge-base'}:              # identical stand-ins: nothing to resolve
            assert r['document_effect'] == 0 and r['doc_lo'] == r['doc_hi'] == 0 and r['query_random_share'] == 1
    b = {r['rule']: r for r in analyze.budget(D, use, root / 'pools', draws=3)}
    assert b['uniform 10000']['max_abs_error'] < 1e-9, b['uniform 10000']   # the sample holds every excluded document here
    want = [abs(r['document_effect']) for r in rows if {r['first'], r['second']} == {'mpnet', 'e5-base'}][0]
    assert b['nano only + SDM']['documents_encoded'] >= b['uniform 10000']['documents_encoded'] and b['both 1000 + SDM']['share_of_corpus'] <= 1
    assert b['both 1000']['documents_encoded'] > b['both 100']['documents_encoded'] > b['nano only']['documents_encoded']
    top = D['NanoSciFact']['rows']['mpnet']['state']
    kept = []
    for q in range(12):                                             # coverage against a direct count
        rel = set(top['pair_doc'][top['pair_q'] == q])
        kept.append(np.mean([D['NanoSciFact']['in_O'][x] for x in [x for x in top['top_i'][q] if x not in rel][:10]]))
    one = analyze.coverage({'NanoSciFact': D['NanoSciFact']}, ['mpnet'], {})[0]
    assert abs(one['top10_kept'] - np.mean(kept)) < 1e-12
    rng2 = np.random.default_rng(8)                                  # the normal model recovers normal scores
    for _ in range(5):
        N, S = 40_000, rng2.normal(0.3, 0.1, 40_000)
        pick = rng2.choice(N, 10_000, replace=False)
        thr = np.array([0.52, 0.6, 0.68], dtype=np.float32)
        st = dict(thr=thr, record_s=S[pick][None])
        got = analyze.modelled(st, dict(q=np.zeros(3, int), m=np.arange(3)), np.ones(10_000, bool), N)
        expect = N * np.array([0.5 * erfc((x - 0.3) / (0.1 * 2 ** 0.5)) for x in thr])
        assert (np.abs(got - expect) < 0.12 * expect + 0.5).all(), (got, expect)
    assert abs(b['nano only']['median_abs_error'] - want) < 1e-9
    rng = np.random.default_rng(5)
    for _ in range(40):                                            # sharp bounds against every within-band matching
        n = int(rng.integers(2, 7))
        x, y = rng.integers(0, 10, n), rng.integers(0, 12, n)
        for k in (0, 2, 8):
            g = k // (1 + x) if k else np.zeros(n, int)
            groups = [np.flatnonzero(g == v) for v in np.unique(g)]
            vals = []
            for combo in product(*[list(permutations(y[i])) for i in groups]):
                z = y.astype(float).copy()
                for i, c in zip(groups, combo):
                    z[i] = c
                vals.append((1 / (1 + x + z)).mean())
            lo, hi = analyze.ends(x, y, k)
            assert abs(lo - min(vals)) < 1e-12 and abs(hi - max(vals)) < 1e-12
    dec, best = analyze.decisions([dict(released=1.5, nano=1.2, nano_queries_full_corpus=0.8, full=0.4), dict(released=-2, nano=-0.3, nano_queries_full_corpus=-1.5, full=0.9)],
                                  dict(released=dict(a=1, b=0), nano=dict(a=1, b=0), nano_queries_full_corpus=dict(a=1, b=0), full=dict(a=0, b=2)))
    assert best['regret_full_points'] == dict(released=2, nano=2) and best['opposite_order'] == dict(released=1, nano=1) and best['largest_opposite_gap'] == dict(released=2, nano=0.3)
    one = [d for d in dec if d['min_gain'] == 1 and d['decided_on'] == 'nano' and d['reference'] == 'nano_queries_full_corpus'][0]
    assert (one['switch_on_nano_only'], one['switch_on_reference_only']) == (1, 1), one
    print('analysis ok:', len(rows), 'pairs; bounds match every matching in 120 small cases')


def bm25_check(root, sets, truth):
    """Counts from bm25_run.py against sorting its own full score arrays. Needs bm25s, so it is skipped on the laptop."""
    try:
        import bm25s
    except ImportError:
        print('bm25s not installed: BM25 check skipped')
        return
    import bm25_run
    for name in sets:
        sys.argv = ['bm25_run', '--data', str(root / 'data'), '--out', str(root / 'bm25'), '--dataset', name, '--threads', '2']
        bm25_run.main()
        j = json.loads((root / 'data' / f'{name}.json').read_text(encoding='utf8'))
        z = np.load(root / 'data' / f'{name}.npz')
        in_O = np.unpackbits(z['in_O'], count=int(z['n_docs'])).astype(bool)
        store = pq.read_table(root / 'data' / j['group'] / 'docs.parquet')
        ids, texts = store['id'].to_pylist(), store['text'].to_pylist()
        idrank = np.load(root / 'data' / j['group'] / 'idrank.npy')
        gone, here = [x['gone'] for x in j['queries']], np.setdiff1d(np.arange(len(ids)), z['absent'])
        index = bm25s.BM25()
        index.index(bm25s.tokenize([texts[i] for i in here], stopwords='en', show_progress=False), show_progress=False)       # its own corpus only
        npz = np.load(root / 'bm25' / f'bm25__{name}.npz')
        got = metrics.nano_metrics({k.split('/', 1)[1]: npz[k] for k in npz.files}, idrank, in_O, gone)
        O = np.flatnonzero(in_O)
        top = np.load(root / 'bm25' / f'bm25__{name}.npz')
        full = metrics.all_metrics({k.split('/', 1)[1]: top[k] for k in top.files}, [{int(d): g for d, g in x['rel'].items()} for x in j['queries']], idrank, gone)
        tied = 0
        for i, x in enumerate(j['queries']):
            q = x['id']
            t = bm25s.tokenize([truth[name]['Q'][q]], stopwords='en', show_progress=False, return_ids=False)[0]
            s = np.full(len(ids), -np.inf, dtype=np.float32)
            s[here] = index.get_scores(t) if t else 0
            s[[x == q for x in ids]] = -np.inf
            rel = {d: g for d, g in truth[name]['rel'][q].items() if g > 0}
            g = sorted(rel.values(), reverse=True)
            for where, cand in (('O', O), ('C', here)) if i < len(got) else (('C', here),):
                order = sorted((c for c in cand if ids[c] != q), key=lambda x: (-s[x], [-b for b in ids[x].encode('utf8')] + [0]))
                want = sum(rel[ids[x]] / np.log2(r + 1) for r, x in enumerate(order[:10], 1) if ids[x] in rel) / sum(v / np.log2(k + 2) for k, v in enumerate(g[:10]))
                assert i >= len(got) or abs(got[i][f'ndcg_{where}'] - want) < 1e-9, (name, q, where, got[i], want)
            assert top[f'{name}/all_i'][i].tolist() == order[:20], (name, q, 'top 20 by score and document id')
            assert abs(full[i]['ndcg'] - want) < 1e-9, (name, q, full[i], want)
            tied += s[order[19]] == s[order[20]]
        assert tied > 5, 'the test should contain ties at the cut'
        assert not any(x['own'] in top[f'{name}/all_i'][i] for i, x in enumerate(j['queries']) if x['own'] >= 0), 'own document returned'
        d = json.loads((root / 'bm25' / f'selection__{name}.json').read_text())
        assert d['retained'] == in_O.sum() and d['top10000']['covers_retained'] == 1
    import released
    sys.argv = ['released', '--hf', str(root / 'hf'), '--data', str(root / 'data'), '--out', str(root / 'released_bm25'), '--system', 'bm25', '--datasets', *sets]
    released.main()
    z = np.load(root / 'released_bm25/bm25.npz')
    assert all(np.isfinite(z[k]).all() and (z[k] <= 1).all() for k in z.files) and max(z[k].max() for k in z.files) > 0
    print('BM25 ok:', ', '.join(sets))


def gate_check(root):
    """A system is cleared only when every published value is within one point and at least three exist."""
    import shutil
    D, M = root / 'gate_data', root / 'gate_merged'
    M.mkdir()
    shutil.copytree(root / 'data' / 'scifact', D / 'scifact')
    three = ('NanoSciFact', 'NanoNFCorpus', 'NanoArguAna')
    for name in three:                                                # the same synthetic data set under three names
        shutil.copy(root / 'data/NanoSciFact.json', D / f'{name}.json')
        for s in ('mpnet', 'e5-base', 'bge-base'):
            shutil.copy(root / f'merged2/{s}__NanoSciFact.npz', M / f'{s}__{name}.npz')
    (M / 'bge-base__NanoArguAna.npz').unlink()                        # a result is missing
    j = json.loads((D / 'NanoSciFact.json').read_text(encoding='utf8'))
    rel, idrank, gone = [{int(d): g for d, g in q['rel'].items()} for q in j['queries']], np.load(D / 'scifact/idrank.npy'), [q['gone'] for q in j['queries']]
    v = {s: 100 * np.mean([m['ndcg'] for m in metrics.all_metrics(np.load(M / f'{s}__NanoSciFact.npz'), rel, idrank, gone)]) for s in ('mpnet', 'e5-base', 'bge-base')}
    pub = {'mpnet': dict(SciFact=v['mpnet'] + .4, NFCorpus=v['mpnet'] - .9, ArguAna=v['mpnet']), 'e5-base': dict(SciFact=v['e5-base'] + 1.5, NFCorpus=v['e5-base'], ArguAna=v['e5-base']),
           'bge-base': dict(SciFact=v['bge-base'], NFCorpus=v['bge-base'], ArguAna=v['bge-base'])}
    (root / 'pub.json').write_text(json.dumps(pub))
    collect.gate(D, M, root / 'pub.json', root / 'ok')
    assert [p.name for p in (root / 'ok').iterdir()] == ['mpnet'], list((root / 'ok').iterdir())
    print('gate ok: cleared, off by 1.5 and incomplete systems told apart')


if __name__ == '__main__':
    main()
