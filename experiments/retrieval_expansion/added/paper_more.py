"""Numbers of the NanoBEIR study that were chosen after the results had been read (2026-12-25), kept apart from paper_numbers.json, whose content was fixed before.

python -B -P -X utf8 paper_more.py FOLDER EXPORT.npz [--json FILE]        (FOLDER: unpacked retrieval.tgz)
"""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
UNTITLED = {'NanoMSMARCO': 'msmarco', 'NanoFiQA2018': 'fiqa', 'NanoQuoraRetrieval': 'quora'}      # NanoBEIR's text equals ours up to repaired characters: BEIR has no titles here
ENCODERS = {'bge-large': 'bge-large-en-v1.5', 'bge-base': 'bge-base-en-v1.5', 'e5-large': 'e5-large-v2', 'e5-base': 'e5-base-v2'}
DECODERS = {'qwen3-8b': 'Qwen3-Embedding-8B', 'qwen3-4b': 'Qwen3-Embedding-4B', 'qwen3-0.6b': 'Qwen3-Embedding-0.6B', 'e5-mistral': 'e5-mistral-7b'}


def table(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('export', type=Path)
    ap.add_argument('--json', type=Path, default=HERE.parent / 'paper_more.json')
    a = ap.parse_args()
    R, B, E = a.folder / 'results', a.folder / 'builders', np.load(a.export)
    P = [{k: (v if k in ('first', 'second') else float(v)) for k, v in r.items()} for r in table(R / 'pairs_ndcg.tsv')]
    S = {r['system']: r for r in table(R / 'systems.tsv')}
    ch = {r['system']: float(r['change']) for r in table(B / 'changes.tsv')}
    out = {}

    def group(rows):
        v = [(abs(r['document_effect']), abs(r['nano_queries_full_corpus']) > abs(r['nano']), int(r['doc_resolved'])) for r in rows]
        t = [(abs(r['full'] - r['released']), abs(r['full']) > abs(r['released'])) for r in rows]
        return dict(pairs=len(v), median=median(x for x, *_ in v), smallest=min(x for x, *_ in v), largest=max(x for x, *_ in v), wider=sum(w for _, w, _ in v), resolved=sum(h for *_, h in v), resolved_wider=sum(h and w for _, w, h in v),
                    all_median=median(x for x, _ in t), all_largest=max(x for x, _ in t), all_smallest=min(x for x, _ in t), all_wider=sum(w for _, w in t), all_above_1=sum(x > 1 for x, _ in t))
    has = lambda r, s: s in (r['first'], r['second'])
    out['pairs'] = dict(bm25=group([r for r in P if has(r, 'bm25')]), other=group([r for r in P if not has(r, 'bm25')]), gte_large=group([r for r in P if has(r, 'gte-large') and not has(r, 'bm25')]), rest=group([r for r in P if not has(r, 'gte-large') and not has(r, 'bm25')]))
    out['order'] = dict(documents=sum(r['nano'] * r['nano_queries_full_corpus'] < 0 for r in P), largest_flipped_on_nano=max(abs(r['released']) for r in P if r['released'] * r['full'] < 0))
    side = lambda x, d: (x >= d) - (x <= -d)
    out['decisions_by_pair'] = {f'{d:g}'.replace('.', '_'): dict(released_full=sum(side(r['released'], d) != side(r['full'], d) for r in P), documents=sum(side(r['nano'], d) != side(r['nano_queries_full_corpus'], d) for r in P)) for d in (.5, 1, 2)}
    q = [r['query_random_share'] for r in P]                   # how often a random set of as many queries misses the full gap by at least as much
    out['queries'] = dict(percent=5, random_share_median=median(q), below_5=sum(x < .05 for x in q))
    loss = {s: -v for s, v in ch.items()}
    out['loss'] = dict(smallest=min(loss.values()), largest=max(loss.values()), smallest_system=min(loss, key=loss.get), largest_system=max(loss, key=loss.get), second_largest=sorted(loss.values())[-2])
    x, y = (np.array([v[s] for s in S]) for v in ({s: float(r['top10_kept']) for s, r in S.items()}, loss))
    keep = np.array([s not in ('bm25', 'gte-large') for s in S])
    rank = lambda v: np.argsort(np.argsort(v))
    corr = lambda u, v: float(np.corrcoef(u, v)[0, 1])
    out['kept_and_loss'] = dict(pearson=corr(x, y), spearman=corr(rank(x), rank(y)), pearson_other14=corr(x[keep], y[keep]), spearman_other14=corr(rank(x[keep]), rank(y[keep])))
    # whose lists do the documents come from
    sel = out['selection'] = dict(depth=500, next_depth=1000)
    systems = list(S)
    cover = {s: {n: float(((E[f'{n}/{s}/best_rank'] > 0) & (E[f'{n}/{s}/best_rank'] <= 500)).mean()) for n in UNTITLED} for s in systems}
    for n, k in UNTITLED.items():
        g, b = (E[f'{n}/{s}/best_rank'] for s in ('gte-large', 'bm25'))
        kept, judged = (np.unpackbits(E[f'{n}/gte-large/{w}'], axis=1)[:, :1000].astype(bool) for w in ('kept', 'judged'))
        L = E[f'{n}/gte-large/length']
        X = [kept[q, :L[q]][~judged[q, :L[q]]] for q in range(len(L))]
        far = (g == 0) | (g > 500)
        share = lambda i, j: float(np.concatenate([v[i:j] for v in X]).mean())
        blocks = [share(i, i + 100) for i in range(0, 500, 100)]
        sel[k] = dict(unjudged=len(g), gte_500=cover['gte-large'][n], bm25_500=cover['bm25'][n], next_500=max(cover[s][n] for s in systems if s != 'gte-large'), outside_500=int(far.sum()), outside_500_in_bm25_100=int((far & (b > 0) & (b <= 100)).sum()),
                      kept_first_smallest=min(blocks), kept_first_largest=max(blocks), kept_1_500=share(0, 500), kept_501_1000=share(500, 1000), per_query_median=float(np.median([v[:500].sum() for v in X])), per_query_smallest=int(min(v[:500].sum() for v in X)),
                      per_query_largest=int(max(v[:500].sum() for v in X)))
    sel['smallest'], sel['largest'] = (f(sel[k]['gte_500'] for k in UNTITLED.values()) for f in (min, max))
    sel['bm25_smallest'], sel['bm25_largest'] = (f(sel[k]['bm25_500'] for k in UNTITLED.values()) for f in (min, max))
    sel['next_smallest'], sel['next_largest'] = (f(sel[k]['next_500'] for k in UNTITLED.values()) for f in (min, max))
    rule = {(r['dataset'], r['lists'], int(r['depth'])): float(r['covers_retained']) for r in table(B / 'rule.tsv')}
    titled = [n for n in dict.fromkeys(k[0] for k in rule) if n not in UNTITLED]
    sel['titled'] = dict(collections=len(titled), gte_500_smallest=min(rule[n, 'gte-large', 500] for n in titled), gte_500_largest=max(rule[n, 'gte-large', 500] for n in titled))
    # our scores next to published ones
    pub = {r['model']: float(r['nanobeir']) for r in table(HERE.parent / 'published_models.tsv')}
    diff = lambda names: [float(S[s]['released']) - pub[m] for s, m in names.items()]
    out['published'] = dict(encoders=len(ENCODERS), encoders_largest=max(map(abs, diff(ENCODERS))), decoders=len(DECODERS), decoders_smallest=min(map(abs, diff(DECODERS))), decoders_largest=max(map(abs, diff(DECODERS))), decoders_below=sum(d < 0 for d in diff(DECODERS)))
    per = {(r['dataset'].lower(), r['system']): float(r['released']) for r in table(R / 'systems_by_dataset.tsv')}
    post = {r['dataset'].lower(): float(r['nano_base']) for r in table(HERE.parent / 'published_pair.tsv')}
    d = [abs(per[n, 'e5-mistral'] - v) for n, v in post.items()]
    out['post'] = dict(ours=float(S['e5-mistral']['released']), theirs=sum(post.values()) / 13, limit=3, within_3=sum(round(v, 1) <= 3.0 for v in d), largest=max(d))
    limits = re.search(r'^MEDIAN, LARGEST = ([\d.]+), ([\d.]+)', (HERE / 'merge_parts.py').read_text(encoding='utf8'), re.M)
    out['limits'] = dict(median=float(limits[1]), largest=float(limits[2]))
    a.json.write_text(json.dumps(out, indent=1), encoding='utf8', newline='\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
