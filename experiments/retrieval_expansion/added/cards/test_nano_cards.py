"""Checks of nano_cards.py on made-up collections in the real file formats. No downloads, no scores, under a minute.

python -B test_nano_cards.py --tool TOOL/src [--schema scopecard-0.3.schema.json]
The expected numbers are enumerated from the made-up tables with plain Python sets. prepare.py audits the same files with other code.
"""
import argparse
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from systems import DATASETS

RUN = [sys.executable, '-B', '-X', 'utf8']
TITLES = {'msmarco': 0, 'fiqa': 0, 'quora': 0, 'arguana': .3}                        # share of documents with a title; 1 elsewhere
WORDS = 'caf\u00e9 na\u00efve \u201cquoted\u201d plain words here'.split()


def store(folder, sub, cols, shards=1):
    (folder / sub).mkdir(parents=True, exist_ok=True)
    t = pa.table(cols)
    for k, rows in enumerate(np.array_split(np.arange(t.num_rows), shards)):
        pq.write_table(t.take(pa.array(rows)), folder / sub / f'train-{k:05d}-of-{shards:05d}.parquet', row_group_size=97)


def collections(root, rng):
    """13 pairs of full collection and release. Returns the plain tables from which the expected numbers are enumerated."""
    truth, wiki = {}, None
    for name, (beir, split) in DATASETS.items():
        n = int(rng.integers(260, 700))
        plain = [' '.join(rng.choice(WORDS, 6)) + f' body {i} of {beir}' for i in range(n)]
        title = [f'Title {i}' if rng.random() < TITLES.get(beir, 1) else '' for i in range(n)]
        ids = [str(3 * i + 1) if beir in ('msmarco', 'fiqa') else f'{beir}-{i}' for i in rng.permutation(n)]
        if beir == 'fever':
            wiki = ids, title, plain
        if beir == 'climate-fever':                                                 # nearly the same passages
            ids, title, plain = (x[:-9] + y for x, y in zip(wiki, ([f'extra{i}' for i in range(12)], [f'Extra {i}' for i in range(12)], [f'more {i}' for i in range(12)])))
        docs = dict(zip(ids, zip(title, plain)))
        if beir == 'msmarco':                                                       # half of them garbled in the full collection
            docs = {d: (t, p.encode('utf8').decode('latin-1') if k % 2 else p) for k, (d, (t, p)) in enumerate(docs.items())}
        nq = 49 if beir == 'webis-touche2020' else int(rng.integers(60, 140))
        queries = {str(i + 1): f'question {i}' for i in range(nq)} if beir in ('msmarco', 'fiqa') else {f'q{i}': f'question {i}' for i in range(nq)}
        if beir == 'arguana':                                                       # a query is itself a document
            queries = {d: '  '.join(docs[d][1].split()) if i % 2 else docs[d][1] for i, d in enumerate(ids[:nq - 4])} | {f'q{i}': 'no document' for i in range(4)}
        rel = {q: {str(d): int(g) for d, g in zip(rng.choice(ids, 6, replace=False), rng.integers(0, 3, 6)) if d != q} for q in queries}
        rel = {q: r if any(r.values()) else {**r, ids[0] if ids[0] != q else ids[1]: 1} for q, r in rel.items()}
        some = list(queries)
        keep_q = sorted(rng.choice(some, min(50, nq), replace=False).tolist())
        if beir == 'arguana':
            for q in [q for q in some if q not in keep_q][:3]:
                rel[q]['missing document'] = 1
        if beir == 'fiqa':                                                          # judged relevant for itself: BEIR never returns it
            own = [q for q in keep_q if q in docs][0]
            rel[own][own] = 1
        if beir != 'webis-touche2020':
            queries['unjudged'], rel['only irrelevant'], queries['only irrelevant'] = 'no judgment', {ids[2]: 0}, 'nothing relevant'
        hf = root / f'BeIR__{beir}'
        cols = dict(_id=list(docs), title=[t for t, _ in docs.values()], text=[p for _, p in docs.values()])
        store(hf, 'corpus', cols, shards=int(rng.integers(1, 4)))
        store(hf, 'queries', dict(_id=list(queries), title=[''] * len(queries), text=list(queries.values())))
        (root / f'BeIR__{beir}-qrels').mkdir()
        (root / f'BeIR__{beir}-qrels/{split}.tsv').write_text('query-id\tcorpus-id\tscore\n' + ''.join(f'{q}\t{d}\t{g}\n' for q, r in rel.items() for d, g in r.items()), encoding='utf8')
        good = {q: {d for d, g in r.items() if g > 0} for q, r in rel.items() if any(r.values()) and q in queries}
        share = .85 if beir == 'nfcorpus' else .3
        kept = {d for q in keep_q for d in good[q] if d in docs and (d != q or d == keep_q[0])} | {d for d in docs if rng.random() < share}
        right = {d: dict(zip(ids, plain))[d] for d in kept}                         # no title, characters correct
        nano = root / f'zeta-alpha-ai__{name}'
        store(nano, 'corpus', dict(_id=sorted(kept), text=[right[d] for d in sorted(kept)]))
        store(nano, 'queries', dict(_id=keep_q, text=[queries[q] for q in keep_q]))
        pairs = [(q, d) for q in keep_q for d in sorted(good[q]) if d in docs]
        store(nano, 'qrels', {'query-id': [p[0] for p in pairs], 'corpus-id': [p[1] for p in pairs]})
        truth[name] = dict(beir=beir, split=split, docs=docs, good=good, queries=queries, keep_q=keep_q, kept=kept, right=right, pairs=pairs)
    return truth


def expect(t):
    """Every number of a card that can be enumerated."""
    docs, kept, W = set(t['docs']), t['kept'], []
    for q in t['keep_q']:
        candidates = docs - t['good'][q] - {q}
        W.append(len(candidates - kept) / len(candidates))
    titled = sum(bool(t['docs'][d][0]) for d in kept)
    garbled = sum(t['right'][d] != t['docs'][d][1] for d in kept)
    depth = {q: len(t['good'][q] & docs) for q in t['good']}
    per = [len(t['good'][q] & docs) for q in t['keep_q']]
    same = [q for q in t['keep_q'] if q in kept]
    return dict(queries=(len(t['good']), len(t['keep_q'])), documents=(len(docs), len(kept)), W_bar=sum(W) / len(W), W_min=min(W), W_max=max(W), W_median=statistics.median(W), titled=titled, garbled=garbled,
                depth_in=[depth[q] for q in t['keep_q']], depth_out=[v for q, v in depth.items() if q not in t['keep_q']], pairs=len(t['pairs']), unjudged=(1 - max(per) / len(kept), 1 - min(per) / len(kept)),
                shared=(sum(q in docs for q in t['good']), sum(q in docs for q in t['keep_q']), len(same)), same_text=sum(t['queries'][q].split() == t['right'][q].split() for q in same))


def check(card, md, t):
    e, ex, h, near = expect(t), card['exclusion'], card['hygiene'], lambda a, b: abs(a - b) < 1e-6
    for (units, included), got in ((e['queries'], ex), (e['documents'], ex['documents'])):
        assert (got['units'], got['included'], got['excluded']) == (units, included, units - included) and near(got['W'], 1 - included / units), got
    pq_ = ex['per_query']
    assert pq_['queries'] == e['queries'][1] and near(pq_['W_bar'], e['W_bar']) and all(near(pq_['W_q'][k], e['W_' + k]) for k in ('min', 'median', 'max')), (pq_, e)
    u = ex['within_query']['unjudged_share']
    assert near(u['min'], e['unjudged'][0]) and near(u['max'], e['unjudged'][1]) and ex['within_query']['corpus_size'] == e['documents'][1]
    for side, key in (('included', 'depth_in'), ('excluded', 'depth_out')):
        got = card['depth_profile'][f'{side}_depth_quantiles']
        assert not e[key] and not got or near(got['50'], statistics.median(e[key])), (got, e[key])
    x = h['texts']
    assert (x['documents'], x['with_title_in_full'], x['title_left_out'], x['characters_corrected'], x['other']) == (e['documents'][1], e['titled'], e['titled'], e['garbled'], 0), x
    assert x['equal'] == e['documents'][1] - e['titled'] - e['garbled'] and x['queries'] == x['queries_equal'] == h['judgments']['queries_equal'] == e['queries'][1]
    s = h['shared_ids']
    assert (s['queries_of_full'], s['queries_kept'], s['document_in_release']) == e['shared'] and s['same_text'] == e['same_text'] and card['benchmark']['judgments'] == e['pairs']
    m = card['mapping']
    assert (m['release_ids'], m['mapped_ids'], m['unmapped_ids']) == (e['queries'][1] + e['documents'][1],) * 2 + (0,)
    st = card['scope_statement']
    assert f"of the {e['queries'][0]:,} {t['split']} queries of BEIR " in st and f"against {e['documents'][1]:,} of the {e['documents'][0]:,} documents" in st, st
    assert [round(100 * v, 1) for v in (ex['W'], ex['documents']['W'])] == [float(v) for v in re.findall(r'leaves? out ([\d.]+)%', st)], st
    assert len(card['warnings']) == bool(e['titled']) + bool(e['garbled']) + bool(e['same_text']) and (' Caution: ' in st) == bool(card['warnings'])
    assert f"Queries: {ex['excluded']:,} of {ex['units']:,} excluded, **W = {ex['W']:.4f}**." in md and f"Documents: {ex['documents']['excluded']:,} of" in md and '\nUnits: ' not in md and '## Texts and judgments' in md
    assert not re.search('users|\u2014|None of 0|nan', md), md
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tool', type=Path, required=True)
    ap.add_argument('--schema', type=Path, help='also check the cards against the JSON schema (needs jsonschema)')
    ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args()
    tool = ['--tool', str(a.tool.resolve())]
    cards = lambda *args, code=0: finish([*RUN, str(HERE / 'nano_cards.py'), *tool, *map(str, args)], code)

    def finish(cmd, code):
        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf8')
        assert (r.returncode == 0) == (code == 0) and (code == 0 or 'Traceback' not in r.stderr), r.stdout[-1500:] + r.stderr[-3000:]
        return r.stdout + r.stderr
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        (root / 'hf').mkdir()
        truth = collections(root / 'hf', np.random.default_rng(20261223))
        finish([*RUN, str(HERE.parents[1] / 'prepare.py'), '--hf', str(root / 'hf'), '--out', str(root / 'data')], 0)
        audit = root / 'data/audit.tsv'
        out = cards('--hf', root / 'hf', '--out', root / 'a', '--audit', audit, '--jobs', a.jobs)
        assert '13 cards agree with audit.tsv' in out and 'CARDS_OK 13' in out, out
        files = sorted(p.name for p in (root / 'a').iterdir())
        assert files == sorted(f"nanobeir-{t['beir']}.{x}" for t in truth.values() for x in ('json', 'md')), files
        seen = []
        for t in truth.values():
            base = root / 'a' / f"nanobeir-{t['beir']}"
            card = json.loads(base.with_suffix('.json').read_text(encoding='utf8'))
            seen.append((check(card, base.with_suffix('.md').read_text(encoding='utf8'), t), card))
        assert sum(e['same_text'] > 0 for e, _ in seen) == 1 and sum(e['shared'][2] > 0 for e, _ in seen) == 3 and sum(e['garbled'] > 0 for e, _ in seen) == 1, 'a case is missing from the made-up data'
        assert seen[list(truth).index('NanoTouche2020')][1]['exclusion']['W'] == 0 and seen[list(truth).index('NanoArguAna')][1]['hygiene']['judgments']['relevant_not_in_full'] == 3
        print('ok: 13 cards equal the enumeration and the audit of prepare.py')
        if a.schema:
            import jsonschema
            schema = json.loads(a.schema.read_text(encoding='utf8'))
            for _, card in seen:
                jsonschema.Draft202012Validator(schema).validate(card)
            print('ok: 13 cards follow the published schema')

        digest = lambda d: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
        some = ['NanoSciFact', 'NanoMSMARCO', 'NanoArguAna']
        cards('--hf', root / 'hf', '--out', root / 'b', '--audit', audit, '--datasets', *some)
        assert digest(root / 'b').items() <= digest(root / 'a').items() and len(digest(root / 'b')) == 6
        assert 'CARDS_OK 13' in cards('--check', root / 'a', '--audit', audit)
        print('ok: another run gives the same bytes, and --check accepts them')

        assert 'is not empty' in cards('--hf', root / 'hf', '--out', root / 'b', code=1)
        assert 'wanted' in cards('--check', root / 'b', code=1)
        rows = audit.read_text(encoding='utf8').splitlines()
        k = rows[0].split('\t').index('docs_full')
        for row, column, new in ((1, k, '12'), (4, rows[0].split('\t').index('W_docs'), '0.5')):
            bad = [r.split('\t') for r in rows]
            bad[row][column] = new
            (root / 'bad.tsv').write_text('\n'.join('\t'.join(r) for r in bad) + '\n', encoding='utf8')
            got = cards('--check', root / 'a', '--audit', root / 'bad.tsv', code=1)
            assert 'the cards and the audit differ: ' + bad[row][0] in got and f'audit {new}' in got, got
        shutil.copytree(root / 'a', root / 'c')
        f = root / 'c/nanobeir-scifact.json'
        text = f.read_text(encoding='utf8')
        card = json.loads(text)
        f.write_text(text.replace(f'"W": {card["exclusion"]["W"]}', '"W": 0.123456'), encoding='utf8', newline='\n')
        assert 'nanobeir-scifact: ' in cards('--check', root / 'c', code=1)
        f.write_text(text, encoding='utf8', newline='\n')
        assert 'CARDS_OK 13' in cards('--check', root / 'c')
        print('ok: a changed card, a changed audit, a missing card and a full output folder are refused')

        wrong = root / 'wrong'
        shutil.copytree(root / 'hf', wrong)
        shutil.rmtree(wrong / 'zeta-alpha-ai__NanoSciFact/queries')                  # documents fit, queries do not: 50 ids among hundreds
        shutil.copytree(wrong / 'zeta-alpha-ai__NanoMSMARCO/queries', wrong / 'zeta-alpha-ai__NanoSciFact/queries')
        got = cards('--hf', wrong, '--out', root / 'd', '--datasets', 'NanoSciFact', code=1)
        assert 'NanoSciFact: Only 0 of the 50 queries of the release' in got and not (root / 'd').exists(), got
        nano = wrong / 'zeta-alpha-ai__NanoQuoraRetrieval/corpus'
        t = pq.read_table(next(nano.glob('*.parquet'))).to_pydict()
        shutil.rmtree(nano)
        used = {d for _, d in truth['NanoQuoraRetrieval']['pairs']}
        i = next(i for i, d in enumerate(t['_id']) if d not in used)
        t['_id'][i], t['text'][i - 1] = 'not in BEIR', 'changed text'
        store(wrong / 'zeta-alpha-ai__NanoQuoraRetrieval', 'corpus', t)
        cards('--hf', wrong, '--out', root / 'e', '--datasets', 'NanoQuoraRetrieval')
        card = json.loads((root / 'e/nanobeir-quora.json').read_text(encoding='utf8'))
        assert card['mapping']['unmapped_examples'] == ['d:not in BEIR'] and card['hygiene']['texts']['other'] == 1 and 'differs from BEIR' in card['warnings'][0], card['warnings']
        print('ok: queries of another collection are refused, an unknown document and a changed text are reported')
    print('CARD_TESTS_OK')


if __name__ == '__main__':
    main()
