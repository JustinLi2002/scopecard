"""Build document stores and query files from pinned Hugging Face snapshots, and audit NanoBEIR against BEIR.

python prepare.py --hf SNAPSHOTS --out DATA [--datasets NanoSciFact ...] [--strict]
SNAPSHOTS/BeIR__<name>/, SNAPSHOTS/BeIR__<name>-qrels/ and SNAPSHOTS/zeta-alpha-ai__<Nano name>/ hold the repositories.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from systems import DATASETS

SAMPLE, SEED, ROW_GROUP = 10_000, 20261222, 50_000
SIZES = dict(msmarco=(8841823, 6980), nq=(2681468, 3452), hotpotqa=(5233329, 7405), fever=(5416568, 6666), nfcorpus=(3633, 323), fiqa=(57638, 648),
             arguana=(8674, 1406), quora=(522931, 10000), scidocs=(25657, 1000), scifact=(5183, 300))      # documents and test queries in BEIR
SIZES.update({'climate-fever': (5416593, 1535), 'dbpedia-entity': (4635922, 400), 'webis-touche2020': (382545, 49)})


def table(folder, sub, columns):
    files = sorted((folder / sub).glob('*.parquet'))
    if not files:
        raise FileNotFoundError(folder / sub)
    return pa.concat_tables([pq.read_table(f, columns=columns) for f in files])


def qrels(folder, split):
    out = {}
    with (folder / (split + '.tsv')).open(encoding='utf8', newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            out.setdefault(str(row['query-id']), {})[str(row['corpus-id'])] = int(row['score'])
    return out


def join(title, text):
    title, text = title or '', text or ''
    return (title + ' ' + text).strip() if title else text.strip()


def repaired(text):
    """The text with UTF-8 bytes that were read as Latin-1 decoded properly, or None if it is not of that kind."""
    try:
        return text.encode('latin-1').decode('utf8')
    except UnicodeError:
        return None


def id_rank(ids):
    order = np.argsort(np.array([i.encode('utf8') for i in ids], dtype=object), kind='stable')
    rank = np.empty(len(ids), dtype=np.int64)
    rank[order] = np.arange(len(ids))
    return rank


def write_store(folder, ids, texts):
    folder.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([('id', pa.string()), ('text', pa.string())])       # small batches: no 2 GB string limit
    with pq.ParquetWriter(folder / 'docs.parquet', schema, compression='zstd') as w:
        for i in range(0, len(ids), ROW_GROUP):
            w.write_table(pa.table({'id': ids[i:i + ROW_GROUP], 'text': texts[i:i + ROW_GROUP]}, schema=schema), row_group_size=ROW_GROUP)
    np.save(folder / 'idrank.npy', id_rank(ids))


def nano(folder):
    c = table(folder, 'corpus', ['_id', 'text'])
    q = table(folder, 'queries', ['_id', 'text'])
    r = table(folder, 'qrels', ['query-id', 'corpus-id'])
    docs = dict(zip((str(x) for x in c['_id'].to_pylist()), c['text'].to_pylist()))
    queries = dict(zip((str(x) for x in q['_id'].to_pylist()), q['text'].to_pylist()))
    rel = {}
    for a, b in zip(r['query-id'].to_pylist(), r['corpus-id'].to_pylist()):
        rel.setdefault(str(a), set()).add(str(b))
    return docs, queries, rel


def build(name, hf, out, stores):
    beir, split = DATASETS[name]
    group = stores[beir]
    ids, texts = group['ids'], group['texts']
    here = np.ones(len(ids), dtype=bool)                       # documents of this data set's own corpus in a shared store
    absent = group['absent'].get(beir, np.empty(0, dtype=np.int64))
    here[absent] = False
    index = {d: i for d, i in group['index'].items() if here[i]} if len(absent) else group['index']
    q = table(hf / f'BeIR__{beir}', 'queries', ['_id', 'text'])
    qtext = dict(zip((str(x) for x in q['_id'].to_pylist()), (x or '' for x in q['text'].to_pylist())))
    rels = qrels(hf / f'BeIR__{beir}-qrels', split)
    ndocs, nq, nrel = nano(hf / f'zeta-alpha-ai__{name}')
    missing_docs = [d for d in ndocs if d not in index]        # reported below; scoring needs a decision if any
    known = [d for d in ndocs if d in index]
    in_O = np.zeros(len(ids), dtype=bool)
    in_O[[index[d] for d in known]] = True
    title_kept = sum(ndocs[d].strip() == texts[index[d]] for d in known)
    text_only = sum(ndocs[d].strip() == group['plain'][index[d]] for d in known)
    other = [d for d in known if ndocs[d].strip() != group['plain'][index[d]]]
    decoded = [d for d in other if repaired(group['plain'][index[d]]) == ndocs[d].strip()]
    for d in sorted(set(other) - set(decoded))[:5]:
        print('TEXT DIFFERS', name, d, ascii(ndocs[d][:150]), '| BEIR', ascii(group['plain'][index[d]][:150]))

    def grades(qid):
        return {index[d]: g for d, g in rels.get(qid, {}).items() if g > 0 and d in index and d != qid}

    def gone(qid):                                             # judged relevant but never returned; BEIR keeps them in the ideal
        return [g for d, g in rels.get(qid, {}).items() if g > 0 and (d not in index or d == qid)]
    allq = [qid for qid in rels if (grades(qid) or gone(qid)) and qid in qtext]
    nano_ids = [qid for qid in nq if qid in rels]
    missing_q = [qid for qid in nq if qid not in rels or qid not in qtext]
    order = nano_ids + [qid for qid in allq if qid not in set(nano_ids)]
    rel_nano = [grades(qid) for qid in nano_ids]
    same_qrels = sum(nrel.get(qid, set()) == {d for d, g in rels[qid].items() if g > 0 and d in index} for qid in nano_ids)
    outside = sum(not in_O[d] for r in rel_nano for d in r)
    rng = np.random.default_rng([SEED, list(DATASETS).index(name)])
    U = np.flatnonzero(~in_O & here)
    sample = np.sort(rng.choice(U, size=min(SAMPLE, len(U)), replace=False)) if len(U) else U
    np.savez_compressed(out / f'{name}.npz', in_O=np.packbits(in_O), n_docs=len(ids), n_corpus=int(here.sum()), absent=absent, sample=sample)
    (out / f'{name}.json').write_text(json.dumps(dict(
        group=group['name'], split=split, nano=len(nano_ids), queries=[dict(id=qid, text=qtext[qid], own=index.get(qid, -1),
                                                                           rel={str(k): v for k, v in grades(qid).items()}, gone=gone(qid)) for qid in order]), ensure_ascii=False), encoding='utf8')
    lengths = np.array([len(t) for t in texts])
    return dict(dataset=name, beir=beir, split=split, group=group['name'], docs_nano=len(ndocs), docs_full=int(here.sum()),
                W_docs=1 - len(ndocs) / int(here.sum()), queries_nano=len(nq), queries_full=len(allq), W_queries=1 - len(nano_ids) / len(allq),
                duplicate_ids=group['repeats'], nano_docs_missing=len(missing_docs), nano_queries_missing=len(missing_q), nano_query_text_equal=sum(nq[x].strip() == qtext.get(x, '').strip() for x in nq),
                relevant_outside_O=outside, nano_qrels_equal=same_qrels, nano_pairs=sum(len(r) for r in rel_nano),
                nano_text_title_kept=title_kept, nano_text_without_title=text_only, titles_in_O=sum(texts[index[d]] != group['plain'][index[d]] for d in known),
                own_doc_in_O=sum(bool(in_O[index[x]]) for x in nano_ids if x in index), own_doc_in_full=sum(x in index for x in nano_ids),
                own_doc_all_queries=sum(x in index for x in allq), own_doc_judged_relevant=sum(rels[x].get(x, 0) > 0 for x in allq),
                nano_text_repaired=len(decoded), nano_text_other=len(other) - len(decoded),
                judged_not_in_corpus=sum(g > 0 and d not in index for x in allq for d, g in rels[x].items()),
                queries_nothing_to_find=sum(not grades(x) for x in allq), nano_judged_not_found=sum(len(gone(x)) for x in nano_ids),
                mean_chars_O=float(lengths[in_O].mean()), mean_chars_full=float(lengths[here].mean()))


def stores(names, hf, out):
    """One document store per corpus. FEVER and Climate-FEVER share one if their documents agree."""
    got = {}
    for beir in dict.fromkeys(DATASETS[n][0] for n in names):
        folder = hf / f'BeIR__{beir}'
        titled = 'title' in pq.ParquetFile(sorted((folder / 'corpus').glob('*.parquet'))[0]).schema_arrow.names
        t = table(folder, 'corpus', ['_id', 'title', 'text'] if titled else ['_id', 'text'])
        ids = [str(x) for x in t['_id'].to_pylist()]
        plain = [(x or '').strip() for x in t['text'].to_pylist()]
        texts = [join(a, b) for a, b in zip(t['title'].to_pylist(), plain)] if titled else list(plain)
        repeats = len(ids) - len(set(ids))                  # reported in the audit; kept as a dictionary would: last text, first place
        if repeats:
            last = dict(zip(ids, range(len(ids))))
            ids, plain, texts = list(last), [plain[i] for i in last.values()], [texts[i] for i in last.values()]
        got[beir] = dict(name=beir, ids=ids, texts=texts, plain=plain, repeats=repeats, absent={})
    if {'fever', 'climate-fever'} <= set(got):
        f, c = got['fever'], got['climate-fever']
        fi = dict(zip(f['ids'], range(len(f['ids']))))
        shared = [i for i, d in enumerate(c['ids']) if d in fi]
        if all(c['texts'][i] == f['texts'][fi[c['ids'][i]]] for i in shared):
            extra = [i for i, d in enumerate(c['ids']) if d not in fi]
            n, ci = len(f['ids']), set(c['ids'])
            absent = {'fever': np.arange(n, n + len(extra)), 'climate-fever': np.array([i for i, d in enumerate(f['ids']) if d not in ci], dtype=np.int64)}
            merged = dict(name='fever-wiki', absent=absent, ids=f['ids'] + [c['ids'][i] for i in extra], texts=f['texts'] + [c['texts'][i] for i in extra],
                          plain=f['plain'] + [c['plain'][i] for i in extra], repeats=f['repeats'] + c['repeats'])
            got['fever'] = got['climate-fever'] = merged
    for g in {id(v): v for v in got.values()}.values():
        g['index'] = {d: i for i, d in enumerate(g['ids'])}
        write_store(out / g['name'], g['ids'], g['texts'])
    return got


def corpora(names):
    fever = [n for n in names if DATASETS[n][0] in ('fever', 'climate-fever')]
    return ([fever] if fever else []) + [[n] for n in names if n not in fever]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hf', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--datasets', nargs='*', default=list(DATASETS))
    ap.add_argument('--strict', action='store_true', help="stop unless every size equals BEIR's and nothing needs a decision")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for names in corpora(a.datasets):                       # one corpus in memory at a time
        got = stores(names, a.hf, a.out)
        rows += [build(n, a.hf, a.out, got) for n in names]
        del got
        print('built', ', '.join(names), flush=True)
    with (a.out / 'audit.tsv').open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    flagged = []
    for r in rows:
        print(json.dumps(r))
        if (r['relevant_outside_O'] or r['nano_queries_missing'] or r['nano_docs_missing'] or r['duplicate_ids']
                or r['nano_qrels_equal'] != r['queries_nano'] or r['nano_query_text_equal'] != r['queries_nano']
                or (a.strict and (r['docs_full'], r['queries_full']) != SIZES[r['beir']])):
            flagged.append(r['dataset'])
            print('ATTENTION', r['dataset'], 'needs a decision before scoring')
    if a.strict and flagged:
        sys.exit('stopped: ' + ', '.join(flagged))


if __name__ == '__main__':
    main()
