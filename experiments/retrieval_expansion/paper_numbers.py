"""Collect the numbers of the NanoBEIR study that the paper reports into paper_numbers.json, the source of its number tags.

python paper_numbers.py [--results RESULTS] [--builders BUILDERS] [--out FILE]
Without --results only the audit is written, which was final before any score. Written on 2026-12-22, before any result was fetched:
what the paper reports about documents, queries, decisions, histograms and the budget is fixed here (design, Sections 5, 6 and 13).
"""
import argparse
import csv
import json
import runpy
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
AUDIT = HERE / 'stored/audit.tsv'
PUBLISHED = HERE / 'published_pair.tsv'          # two models scored by others on NanoBEIR and on the full collections; see published_pair.md
PUBLISHED_MODELS = HERE / 'published_models.tsv'  # 18 models scored by others on NanoBEIR and on BEIR; see published_models.md
PUBLISHED_FULL = HERE / 'published_full13.tsv'    # full-collection scores in the cards of 14 of these models; see published_full13.md
TRAINING_SETS = HERE / 'training_sets.tsv'          # training data that the developers of the embedding models name; see training_sets.md


def table(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def audit():
    rows = {r['dataset']: {k: float(v) if k.startswith(('W_', 'mean_')) else int(v) for k, v in r.items() if k not in ('dataset', 'beir', 'split', 'group')} for r in table(AUDIT)}
    col = lambda k: [r[k] for r in rows.values()]
    same = [r for r in rows.values() if r['nano_query_text_equal'] == r['nano_qrels_equal'] == r['queries_nano'] and not (r['nano_docs_missing'] or r['nano_queries_missing'] or r['relevant_outside_O'])]
    assert len(rows) == len(same) == 13 and not sum(col('nano_text_other')) and all(r['nano_text_title_kept'] + r['titles_in_O'] >= r['docs_nano'] - r['nano_text_repaired'] for r in rows.values())
    return dict(collections=len(rows), docs_nano=sum(col('docs_nano')), docs_nano_min=min(col('docs_nano')), docs_nano_max=max(col('docs_nano')), docs_full=sum(col('docs_full')),
                W_docs_min=min(col('W_docs')), W_docs_max=max(col('W_docs')), W_docs_above_90=sum(w > .9 for w in col('W_docs')),
                queries_nano=sum(col('queries_nano')), queries_full=sum(col('queries_full')), W_queries_min=min(col('W_queries')), W_queries_max=max(col('W_queries')),
                titles=sum(col('titles_in_O')), collections_with_titles=sum(t > 0 for t in col('titles_in_O')), repaired=sum(col('nano_text_repaired')),
                shared_ids=sum(col('own_doc_all_queries')) - rows['NanoArguAna']['own_doc_all_queries'], by=rows)


def published():
    rows = {r['dataset']: {k: float(v) for k, v in r.items() if k != 'dataset'} for r in table(PUBLISHED)}
    for r in rows.values():
        r.update(nano_lead=r['nano_tuned'] - r['nano_base'], full_lead=r['full_tuned'] - r['full_base'])
        r['lead_change'] = r['full_lead'] - r['nano_lead']
    mean = {k: sum(r[k] for r in rows.values()) / len(rows) for k in next(iter(rows.values()))}
    change = {n: r['lead_change'] for n, r in rows.items()}
    return dict(mean=mean, by=rows, narrower_most=min(change, key=change.get), wider_most=max(change, key=change.get), opposite=sum(r['nano_lead'] * r['full_lead'] < 0 for r in rows.values()))


def published_models(min_gain=1.0):
    """Order, gaps and decisions in published mean scores of 18 models (added on 2026-12-22)."""
    rows = [dict(family=r['family'], model=r['model'], beir=float(r['beir']), nano=float(r['nanobeir'])) for r in table(PUBLISHED_MODELS)]
    rank = lambda v: [sorted(v, reverse=True).index(x) + 1 for x in v]      # no ties in the table
    rho = {}
    for f in ('encoder', 'decoder'):
        a, b = (rank([r[k] for r in rows if r['family'] == f]) for k in ('beir', 'nano'))
        rho[f] = 1 - 6 * sum((x - y) ** 2 for x, y in zip(a, b)) / (len(a) * (len(a) ** 2 - 1))
    pairs = [(a, b, a['nano'] - b['nano'], a['beir'] - b['beir']) for i, a in enumerate(rows) for b in rows[i + 1:]]
    change = {f"{a['model']} / {b['model']}": abs(x - y) for a, b, x, y in pairs}
    ordered = [(x, y) for _, _, x, y in pairs] + [(-x, -y) for _, _, x, y in pairs]
    return dict(models=len(rows), family_size=sum(r['family'] == 'encoder' for r in rows), spearman=rho, pairs=len(pairs), opposite=sum(x * y < 0 for _, _, x, y in pairs),
                change_median=median(change.values()), change_largest=max(change.values()), change_largest_pair=max(change, key=change.get), change_above_1=sum(c > 1 for c in change.values()),
                min_gain=min_gain, switch_nano=sum(x >= min_gain for x, _ in ordered), switch_beir=sum(y >= min_gain for _, y in ordered),
                switch_nano_only=sum(x >= min_gain > y for x, y in ordered), switch_beir_only=sum(y >= min_gain > x for x, y in ordered))


def published_same13(min_gain=1.0):
    """The published comparison on NanoBEIR's own 13 collections: its means from published_models.tsv, the full means from model cards (added on 2026-12-23)."""
    listed, full, agree = {r['model']: (float(r['nanobeir']), float(r['beir'])) for r in table(PUBLISHED_MODELS)}, {}, []
    for r in table(PUBLISHED_FULL):
        v = {k: float(x) for k, x in r.items() if k not in ('model', 'card')}
        assert len(v) == 15
        full[r['model']] = sum(x for k, x in v.items() if k not in ('trec-covid', 'cqadupstack')) / 13
        if abs(sum(v.values()) / 15 - listed[r['model']][1]) <= .1:        # the listed BEIR mean covers these 15
            agree.append(r['model'])

    def compare(models):
        pairs = [(listed[a][0] - listed[b][0], full[a] - full[b]) for i, a in enumerate(models) for b in models[i + 1:]]
        change, ordered, side = [abs(x - y) for x, y in pairs], pairs + [(-x, -y) for x, y in pairs], lambda x: (x >= min_gain) - (x <= -min_gain)
        return dict(models=len(models), pairs=len(pairs), opposite=sum(x * y < 0 for x, y in pairs), change_median=median(change), change_largest=max(change), change_above_1=sum(c > 1 for c in change),
                    wider=sum(abs(y) > abs(x) for x, y in pairs), decisions_differ=sum(side(x) != side(y) for x, y in pairs),
                    switch_nano_only=sum(x >= min_gain > y for x, y in ordered), switch_full_only=sum(y >= min_gain > x for x, y in ordered))
    return dict(**compare(list(full)), min_gain=min_gain, agree=compare(agree))


def training_sets():
    """Embedding models whose developers name the training part of a collection's data set (added on 2026-12-22)."""
    rows, sets = table(TRAINING_SETS), ('msmarco', 'nq', 'hotpotqa', 'fever')
    assert sorted(r['system'] for r in rows) == sorted(set(runpy.run_path(str(HERE / 'systems.py'))['SYSTEMS']) - {'bm25'})
    return dict(models=len(rows), any=sum(any(int(r[k]) for k in sets) for r in rows), **{k: sum(int(r[k]) for r in rows) for k in sets})


def about(rows, key='document_effect', before='nano', after='nano_queries_full_corpus', resolved='doc_resolved'):
    """One effect on the gaps of all pairs."""
    size, hit = [abs(float(r[key])) for r in rows], [r for r in rows if resolved and int(r[resolved])]
    grows = lambda r: abs(float(r[after])) > abs(float(r[before]))
    out = dict(pairs=len(rows), median=median(size), largest=max(size), wider=sum(map(grows, rows)), narrower=sum(not grows(r) for r in rows), opposite=sum(float(r[before]) * float(r[after]) < 0 for r in rows))
    if resolved:
        out.update(resolved=len(hit), resolved_wider=sum(map(grows, hit)), resolved_narrower=sum(not grows(r) for r in hit), smallest_resolved=min((abs(float(r[key])) for r in hit), default=None))
    return out


def results(folder):
    P = {k: table(folder / f'pairs_{k}.tsv') for k in ('ndcg', 'mrr', 'recall', 'recall100')}
    systems, s = table(folder / 'systems.tsv'), json.loads((folder / 'summary.json').read_text(encoding='utf8'))
    pairs = P['ndcg']
    out = dict(systems=len(systems), pairs=len(pairs), critical_value=s['simultaneous_critical_value'], order_changes=s['order_changes'], documents={k: about(r) for k, r in P.items()})
    assert out['documents']['ndcg']['resolved'] == s['resolved_document_effects'] and len(pairs) == len(systems) * (len(systems) - 1) // 2
    for r in pairs:
        r['protocol_resolved'] = int(float(r['protocol_lo']) > 0 or float(r['protocol_hi']) < 0)
    out['protocol'] = about(pairs, 'protocol_effect', 'released', 'nano', 'protocol_resolved')
    out['queries'] = about(pairs, 'query_effect', 'nano_queries_full_corpus', 'full', None)
    out['released_to_full'] = dict(about([dict(r, change=float(r['full']) - float(r['released'])) for r in pairs], 'change', 'released', 'full', None))
    out['decisions'] = {f"{r['decided_on']}_{r['reference']}_{str(float(r['min_gain'])).replace('.', '_')}": {k: int(r[k]) for k in ('ordered_pairs', 'switch_on_both', 'switch_on_nano_only', 'switch_on_reference_only')}
                        for r in table(folder / 'decisions.tsv')}
    out['best'], out['regret'], out['opposite_order'], out['largest_opposite_gap'] = s['best'], s['regret_full_points'], s['opposite_order'], s['largest_opposite_gap']
    out['histograms'] = {f"B{r['bands_floor']}": {k: int(r[k]) for k in ('pairs', 'winner', 'winner_and_direction')} for r in table(folder / 'histograms.tsv')}
    for k in ('top10_kept', 'top100_kept'):
        v = {r['system']: float(r[k]) for r in systems}
        out[k] = dict(smallest=min(v.values()), largest=max(v.values()), smallest_system=min(v, key=v.get), largest_system=max(v, key=v.get), **{'bm25': v['bm25']})
    out['budget'] = {r['rule'].replace(' + ', '_').replace(' ', '_'): {k: float(r[k]) for k in r if k != 'rule'} for r in table(folder / 'budget.tsv')}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path)
    ap.add_argument('--builders', type=Path, help='output folder of added/builders.py')
    ap.add_argument('--out', type=Path, default=HERE / 'paper_numbers.json')
    a = ap.parse_args()
    out = dict(audit=audit(), published=published(), published_models=published_models(), published_same13=published_same13(), training_sets=training_sets(), **(results(a.results) if a.results else {}))
    if a.builders:
        out['builders'] = json.loads((a.builders / 'builders.json').read_text(encoding='utf8'))
    a.out.write_text(json.dumps(out, indent=1), encoding='utf8', newline='\n')
    print(a.out.name, {k: (len(v) if isinstance(v, dict) else v) for k, v in out.items()})


if __name__ == '__main__':
    main()
