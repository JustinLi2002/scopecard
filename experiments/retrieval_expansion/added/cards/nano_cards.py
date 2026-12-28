"""Scope cards for NanoBEIR's collections, made with the published ScopeCard package, which is used unchanged.

python nano_cards.py --tool TOOL/src --hf SNAPSHOTS --out CARDS [--audit audit.tsv] [--datasets NanoSciFact ...] [--jobs 6]
python nano_cards.py --tool TOOL/src --check CARDS [--audit audit.tsv]

No audit of the package covers a retrieval collection from which a release leaves out queries and documents. Here the universe is
the full BEIR collection: its test queries with a document judged relevant, and its documents. The package maps the ids, counts,
computes the per-query shares, builds the card and validates it. W is the excluded share of the queries, as on the package's other
query-level cards. exclusion.documents holds the excluded share of the documents, exclusion.per_query that of a query's candidates.
--audit compares every count with the table that prepare.py wrote from the same files with other code, and stops at a difference.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

STUDY = Path(__file__).resolve().parents[2]                             # retrieval_expansion/ or the code folder on the cluster
NAMES = {'msmarco': 'MSMARCO', 'nq': 'NQ', 'hotpotqa': 'HotpotQA', 'fever': 'FEVER', 'climate-fever': 'Climate-FEVER', 'dbpedia-entity': 'DBpedia',
         'fiqa': 'FiQA', 'nfcorpus': 'NFCorpus', 'quora': 'Quora', 'scidocs': 'SCIDOCS', 'arguana': 'ArguAna', 'scifact': 'SciFact',
         'webis-touche2020': 'Touch\u00e9-2020'}
SUPPORT = {'candidates': 'the queries of the release; for each of them, every document of the release', 'structural': True,
           'basis': 'NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full '
                    'collection that is absent from the release is never evaluated.'}
NOTES = ('Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the '
         'queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a '
         'query are the documents not judged relevant for it, without one that has the query\'s own id, which BEIR\'s evaluation never returns. The depth '
         'of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the '
         'candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection '
         'and up to 200 negatives per query, found with BM25 and gte-large (C\u00e2mara 2024). This audit does not check that.')
PROTOCOL = ('ranking of the full collection for a query of the release: its candidates are the documents not judged relevant for it, without one that '
            'has the query\'s own id, which BEIR\'s evaluation never returns')


def package(path):
    """The functions of ScopeCard that are used here. `path` is the folder that holds scopecard/."""
    if not (Path(path) / 'scopecard/card.py').is_file():
        raise SystemExit(f'no ScopeCard package in {path}')
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from scopecard import card, core, io, judgments, mapping, scope
    return SimpleNamespace(card=card, core=core, io=io, judgments=judgments, mapping=mapping, scope=scope)


# ---- the files

def parts(folder):
    files = sorted(folder.glob('*.parquet'))
    if not files:
        raise SystemExit(f'no parquet files in {folder}')
    return files


def column(batch, name):
    return batch.column(batch.schema.get_field_index(name))


def corpus(folder, wanted):
    """Ids of a full collection in file order, the number of repeated ids, and (title, text) of the wanted documents.
    A repeated id keeps its first place and its last text, as in a loader that fills a dictionary."""
    ids, texts, keep = [], {}, pa.array(sorted(wanted), pa.string())
    for f in parts(folder / 'corpus'):
        p = pq.ParquetFile(f)
        use = [c for c in ('_id', 'title', 'text') if c in p.schema_arrow.names]
        for b in p.iter_batches(batch_size=1 << 16, columns=use):
            i = column(b, '_id').cast(pa.string())
            ids += i.to_pylist()
            for r in b.filter(pc.is_in(i, value_set=keep)).to_pylist():
                texts[str(r['_id'])] = (r.get('title') or '', r['text'] or '')
    unique = list(dict.fromkeys(ids))
    return unique, len(ids) - len(unique), texts


def pairs(folder, name, columns):
    rows = [pq.read_table(f, columns=list(columns)) for f in parts(folder / name)]
    return [tuple(r) for t in rows for r in zip(*(t.column(c).to_pylist() for c in columns))]


def full_collection(hf, beir, split, wanted):
    """BEIR's collection: documents, evaluation queries with a document judged relevant, and those judgments."""
    docs, repeated, texts = corpus(hf / f'BeIR__{beir}', wanted)
    text = {str(i): t or '' for i, t in pairs(hf / f'BeIR__{beir}', 'queries', ('_id', 'text'))}
    rel = {}
    with (hf / f'BeIR__{beir}-qrels' / f'{split}.tsv').open(encoding='utf8', newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if int(r['score']) > 0:
                rel.setdefault(r['query-id'], set()).add(r['corpus-id'])
    queries = {q: text[q] for q in rel if q in text}
    return SimpleNamespace(docs=docs, repeated=repeated, texts=texts, queries=queries, rel=rel)


def nano_release(hf, name):
    folder = hf / f'zeta-alpha-ai__{name}'
    rel = {}
    for q, d in pairs(folder, 'qrels', ('query-id', 'corpus-id')):
        rel.setdefault(str(q), set()).add(str(d))
    files = [f for sub in ('corpus', 'queries', 'qrels') for f in parts(folder / sub)]
    return SimpleNamespace(docs={str(i): t or '' for i, t in pairs(folder, 'corpus', ('_id', 'text'))},
                           queries={str(i): t or '' for i, t in pairs(folder, 'queries', ('_id', 'text'))}, rel=rel,
                           sha256={f'{f.parent.name}/{f.name}': hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


# ---- the audit

def decoded(text):
    """The text if its UTF-8 bytes were read as Latin-1 and are now read properly; None if it is not of that kind."""
    try:
        return text.encode('latin-1').decode('utf8')
    except UnicodeError:
        return None


def compare_texts(release, full):
    """Each kept document's text against the one BEIR evaluates: title, a space, text."""
    out = dict(documents=0, with_title_in_full=0, equal=0, title_left_out=0, characters_corrected=0, other=0)
    for d, new in release.docs.items():
        if d not in full.texts:
            continue
        title, text = full.texts[d]
        plain, new = text.strip(), new.strip()
        evaluated = (title + ' ' + text).strip() if title else plain
        out['documents'] += 1
        out['with_title_in_full'] += evaluated != plain
        out['equal' if new == evaluated else 'title_left_out' if new == plain else 'characters_corrected' if new == decoded(plain) else 'other'] += 1
    return dict(out, queries=len(release.queries), queries_equal=sum(t.strip() == full.queries.get(q, '\0').strip() for q, t in release.queries.items()))


def shared_ids(release, full, docs):
    """Queries that have the id of a document, and how many of them are that document."""
    same = [q for q in release.queries if q in release.docs]
    return dict(queries_of_full=sum(q in docs for q in full.queries), queries_kept=sum(q in docs for q in release.queries), document_in_release=len(same),
                judged_relevant=sum(q in full.rel[q] for q in full.queries), judged_relevant_kept=sum(q in full.rel.get(q, ()) for q in release.queries),
                same_text=sum(' '.join(release.queries[q].split()) == ' '.join(release.docs[q].split()) for q in same))


def warnings_for(texts, shared):
    out, n = [], texts['documents']
    some = lambda k: f'All {n:,}' if k == n else f'{k:,} of the {n:,}'
    if texts['title_left_out']:
        out.append(f"{some(texts['title_left_out'])} kept documents lack the title that BEIR's evaluation puts before the text, so a system reads "
                   f"other input here than on the full collection.")
    if texts['characters_corrected']:
        out.append(f"In {texts['characters_corrected']:,} of the {n:,} kept documents, characters that are garbled in BEIR are correct, so a system reads other "
                   f"input here than on the full collection.")
    if texts['other']:
        out.append(f"The text of {texts['other']:,} of the {n:,} kept documents differs from BEIR's in another way.")
    if texts['queries_equal'] < texts['queries']:
        out.append(f"The text of {texts['queries'] - texts['queries_equal']:,} of the {texts['queries']:,} queries differs from BEIR's.")
    if shared['same_text']:
        out.append(f"{shared['same_text']:,} of the {texts['queries']:,} queries are themselves documents of the release. BEIR's evaluation never returns a "
                   f"query's own document. A program that ranks every document of the release can return it.")
    return out


def audit(sc, name, beir, split, release, full, version, source):
    """One card. `release` and `full` are the two collections as read above."""
    uname, nq, nd = f'BEIR {NAMES[beir]}', len(full.queries), len(full.docs)
    units, part = np.empty(nq + nd, dtype=object), np.zeros(nq + nd, dtype=np.int8)
    units[:nq], units[nq:], part[nq:] = ['q:' + q for q in full.queries], ['d:' + d for d in full.docs], 1
    uni = sc.core.Universe(name=uname, version=version, units=units, edges=np.zeros((0, 2), np.int64), part=part)
    ix, docs = uni.index, set(full.docs)
    relevant = [(q, d) for q in full.queries for d in sorted(full.rel[q])]
    uni.edges = np.array(sorted((ix['q:' + q], ix['d:' + d]) for q, d in relevant if d in docs), dtype=np.int64).reshape(-1, 2)

    ids = dict(queries=['q:' + q for q in release.queries], documents=['d:' + d for d in release.docs])
    warn = [w for side in ids for w in sc.mapping.check_mapping(sc.mapping.map_units(ids[side], uni)[1].to_dict(), uname, f'{side} of the release')]
    rel, rep = sc.mapping.map_units(ids['queries'] + ids['documents'], uni, name=name)
    is_query = part == 0
    share = {}
    for side, among in (('queries', is_query), ('documents', ~is_query)):
        share[side] = sc.scope.unit_exclusion(uni, rel.unit_mask, among=among, by_strata=False)
        del share[side]['by_part']
    tests = [ix[q] for q in ids['queries'] if q in ix]
    own = [(ix['q:' + q], ix['d:' + q]) for q in release.queries if 'q:' + q in ix and 'd:' + q in ix]
    per_query = sc.scope.user_shares(uni, rel.unit_mask, tests, own)              # it leaves the documents judged relevant out by itself
    per_query['protocol'] = PROTOCOL
    exclusion = dict(share['queries'], documents=share['documents'], per_query=per_query,
                     within_query=sc.judgments.judgment_profile({q: dict.fromkeys(ds, 1) for q, ds in release.rel.items()}, len(release.docs)))

    texts, shared = compare_texts(release, full), shared_ids(release, full, docs)
    lost = {q: full.rel.get(q, set()) & docs for q in release.queries}
    judgments = dict(queries_equal=sum(release.rel.get(q, set()) == r for q, r in lost.items()), relevant_left_out=sum(len(r - set(release.docs) - {q}) for q, r in lost.items()),
                      relevant_not_in_full=sum(d not in docs for _, d in relevant))
    warn += warnings_for(texts, shared)
    counted = f"the {nq:,} {split} queries of {uname}"
    card = sc.card.build_card(
        benchmark=dict(name=name, files_sha256=release.sha256, queries=len(release.queries), documents=len(release.docs), judgments=sum(map(len, release.rel.values())), source=source),
        universe=dict(name=uname, version=version, units=uni.n, queries=nq, documents=nd, pairs=len(uni.edges), repeated_document_ids=full.repeated, fingerprint=uni.fingerprint()),
        task='query_level', mapping=rep.to_dict(), exclusion=exclusion, depth=sc.scope.depth_profile(uni, rel.unit_mask, uni.depth(), among=is_query),
        hygiene=dict(texts=texts, judgments=judgments, shared_ids=shared), support=SUPPORT, counted=counted, notes=NOTES)
    first, rest = card['scope_statement'].split(f' of {counted}.', 1)
    d = share['documents']
    card['scope_statement'] = (f"{first} of {counted}. Each query is ranked against {d['included']:,} of the {d['units']:,} documents of the full collection, which leaves out "
                               f"{sc.card.pct(d['W'])} of them.{rest}" + (' Caution: ' + ' '.join(warn) if warn else ''))
    card['warnings'] = warn
    problems = sc.card.validate_card(card)
    if problems:
        raise SystemExit(f'{name}: ' + '; '.join(problems))
    return card


def markdown(sc, card):
    """The package's rendering with a line for each side, and a section on texts and judgments."""
    ex, h = card['exclusion'], card['hygiene']
    line = lambda what, e: f"{what}: {e['excluded']:,} of {e['units']:,} excluded, **W = {e['W']:.4f}**."
    old = f"Units: {ex['excluded']} of {ex['units']} excluded, **W = {ex['W']:.4f}**."
    text = sc.card.to_markdown(card)
    assert text.count(old) == 1, card['benchmark']['name']
    t, j, s = h['texts'], h['judgments'], h['shared_ids']
    text = text.replace(old, line('Queries', ex) + '\n' + line('Documents', ex['documents']))
    text += (f"\n## Texts and judgments\n\n"
             f"- **Documents:** {t['documents']:,} compared with the text that BEIR evaluates (title, then text): {t['equal']:,} equal, {t['title_left_out']:,} without the title, "
             f"{t['characters_corrected']:,} with garbled characters corrected, {t['other']:,} different in another way.\n"
             f"- **Queries:** {t['queries_equal']:,} of {t['queries']:,} have the same text and {j['queries_equal']:,} the same judgments; {j['relevant_left_out']:,} documents judged relevant for them are left out.\n")
    if s['queries_of_full']:
        text += (f"- **Shared ids:** {s['queries_of_full']:,} of the {ex['units']:,} queries of the full collection have the id of a document. {s['queries_kept']:,} of them are kept, "
                 f"{s['document_in_release']:,} together with that document, which has the query's text in {s['same_text']:,} cases. "
                 f"{'None' if not s['judged_relevant'] else format(s['judged_relevant'], ',')} of these documents {'is' if s['judged_relevant'] < 2 else 'are'} judged relevant for the query.\n")
    if j['relevant_not_in_full']:
        text += f"- **Judgments without a document:** {j['relevant_not_in_full']:,} judged pairs of the full collection name a document that it does not contain.\n"
    return text


# ---- comparison with the study's own audit

def against_audit(card, row):
    """Differences between a card and the row of prepare.py's audit.tsv, which other code wrote from the same files."""
    ex, h = card['exclusion'], card['hygiene']
    t, j, s, d = h['texts'], h['judgments'], h['shared_ids'], ex['documents']
    ours = dict(docs_nano=d['included'], docs_full=d['units'], queries_nano=ex['included'], queries_full=ex['units'], nano_pairs=card['benchmark']['judgments'] - s['judged_relevant_kept'],
                duplicate_ids=card['universe']['repeated_document_ids'], relevant_outside_O=j['relevant_left_out'], nano_qrels_equal=j['queries_equal'], judged_not_in_corpus=j['relevant_not_in_full'],
                nano_query_text_equal=t['queries_equal'], titles_in_O=t['with_title_in_full'], nano_text_title_kept=t['equal'], nano_text_repaired=t['characters_corrected'],
                own_doc_all_queries=s['queries_of_full'], own_doc_in_full=s['queries_kept'], own_doc_in_O=s['document_in_release'], own_doc_judged_relevant=s['judged_relevant'],
                nano_docs_missing=card['benchmark']['documents'] - d['included'], nano_queries_missing=card['benchmark']['queries'] - ex['included'])
    if t['with_title_in_full'] == t['title_left_out']:                 # the audit counts a kept title as another difference from the bare text
        ours.update(nano_text_other=t['other'], nano_text_without_title=t['equal'] + t['title_left_out'])
    bad = [f'{k}: card {v}, audit {row[k]}' for k, v in ours.items() if int(row[k]) != v]
    return bad + [f'{k}: card {v}, audit {row[k]}' for k, v in (('W_docs', d['W']), ('W_queries', ex['W'])) if abs(float(row[k]) - v) > 1e-6]


# ---- command line

def slug(card):
    return 'nanobeir-' + card['benchmark']['source']['full'].split('@')[0].split('/')[1]


def one(job):
    tool, hf, name, beir, split, revisions = job
    sc, start = package(tool), time.time()
    release = nano_release(hf, name)
    full = full_collection(hf, beir, split, release.docs)
    pin = lambda repo: f'{repo}@{revisions[repo]}'
    source = dict(release=pin(f'zeta-alpha-ai/{name}'), full=pin(f'BeIR/{beir}'), judgments=pin(f'BeIR/{beir}-qrels'), split=split)
    try:
        card = audit(sc, name, beir, split, release, full, f"{source['full']}, {source['judgments']} ({split})", source)
    except sc.io.InputError as e:
        raise SystemExit(f'{name}: {e}')
    return card, time.time() - start


def read_cards(sc, folder):
    cards = [json.loads(f.read_text(encoding='utf8')) for f in sorted(folder.glob('nanobeir-*.json'))]
    for c in cards:
        base = folder / slug(c)
        problems = sc.card.validate_card(c)
        if sc.card.to_json(c) != base.with_suffix('.json').read_bytes().decode('utf8') or markdown(sc, c) != base.with_suffix('.md').read_bytes().decode('utf8'):
            problems.append('the files are not what this program writes for this card')
        if problems:
            raise SystemExit(f'{base.name}: ' + '; '.join(problems))
    return cards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tool', type=Path, required=True, help='the folder that holds scopecard/ (tool/src of the published copy)')
    ap.add_argument('--hf', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--check', type=Path, help='only check the cards in this folder')
    ap.add_argument('--audit', type=Path, help="prepare.py's audit.tsv")
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    if bool(a.check) == bool(a.hf and a.out):
        ap.error('give either --hf and --out, or --check')
    sys.path.insert(0, str(STUDY))
    from systems import DATASETS
    sc, names = package(a.tool), a.datasets or list(DATASETS)
    if a.check:
        cards = read_cards(sc, a.check)
    else:
        if a.out.exists() and any(a.out.iterdir()):
            raise SystemExit(f'{a.out} is not empty')
        revisions = json.loads((STUDY / 'dataset_revisions.json').read_text(encoding='utf8'))
        jobs = [(a.tool, a.hf, n, *DATASETS[n], revisions) for n in names]
        cards = []
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for card, seconds in pool.map(one, jobs):
                print(f"{card['benchmark']['name']}: {seconds:.0f} s", flush=True)
                cards.append(card)
    if sorted(c['benchmark']['name'] for c in cards) != sorted(names):
        raise SystemExit(f"cards of {[c['benchmark']['name'] for c in cards]}, wanted {names}")
    if a.audit:
        with a.audit.open(encoding='utf8', newline='') as f:
            rows = {r['dataset']: r for r in csv.DictReader(f, delimiter='\t')}
        bad = [f"{c['benchmark']['name']} {x}" for c in cards for x in against_audit(c, rows[c['benchmark']['name']])]
        if bad:
            raise SystemExit('the cards and the audit differ: ' + '; '.join(bad))
        print(f'{len(cards)} cards agree with {a.audit.name}')
    if not a.check:
        a.out.mkdir(parents=True, exist_ok=True)
        for c in cards:
            (a.out / f'{slug(c)}.json').write_bytes(sc.card.to_json(c).encode('utf8'))
            (a.out / f'{slug(c)}.md').write_bytes(markdown(sc, c).encode('utf8'))
        read_cards(sc, a.out)
    print(f'CARDS_OK {len(cards)}')


if __name__ == '__main__':
    main()
