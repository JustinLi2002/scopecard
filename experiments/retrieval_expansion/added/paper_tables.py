"""Appendix tables of the NanoBEIR study. Written on 2026-12-25 before the results were fetched: what the tables show is fixed here.

python -B -P -X utf8 paper_tables.py FOLDER [--tables DIR] [--json FILE]
FOLDER is the unpacked retrieval.tgz (results/, builders/, accounting.txt). Writes every number of the tables to paper_tables.json, the source of
their tags, and one LaTeX file per table. No number is typed.
"""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
P4 = HERE.parents[1]
KEY = 'json:retrieval_expansion/paper_tables.json@'
NAME = {'bm25': 'BM25', 'mpnet': 'all-mpnet-base-v2', 'e5-base': 'e5-base-v2', 'e5-large': 'e5-large-v2', 'bge-base': 'bge-base-en-v1.5', 'bge-large': 'bge-large-en-v1.5', 'bge-m3': 'bge-m3',
        'mxbai-large': 'mxbai-embed-large-v1', 'gte-base': 'gte-base-en-v1.5', 'gte-large': 'gte-large-en-v1.5', 'nomic': 'nomic-embed-text-v1.5', 'arctic-l': 'arctic-embed-l-v2.0',
        'qwen3-0.6b': 'Qwen3-Embedding-0.6B', 'qwen3-4b': 'Qwen3-Embedding-4B', 'qwen3-8b': 'Qwen3-Embedding-8B', 'e5-mistral': 'e5-mistral-7b-instruct'}
SETS = {'NanoMSMARCO': 'MSMARCO', 'NanoNQ': 'NQ', 'NanoHotpotQA': 'HotpotQA', 'NanoFEVER': 'FEVER', 'NanoClimateFEVER': 'Climate-FEVER', 'NanoDBPedia': 'DBpedia', 'NanoFiQA2018': 'FiQA',
        'NanoNFCorpus': 'NFCorpus', 'NanoQuoraRetrieval': 'Quora', 'NanoSCIDOCS': 'SCIDOCS', 'NanoArguAna': 'ArguAna', 'NanoSciFact': 'SciFact', 'NanoTouche2020': "Touch\\'e-2020"}
STAGE = dict(R='released', O='nano', C='nano_queries_full_corpus', F='full')
safe = lambda s: s.replace('.', '_').replace(' + ', '_').replace(' ', '_')


def table(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def effect(rows, x, y, resolved=None):
    """One change of the gaps, over the pairs in rows: size, widening and narrowing, order. resolved: names of the two interval columns."""
    v = [(float(r[x]), float(r[y])) for r in rows]
    out = dict(pairs=len(v), median=median(abs(b - a) for a, b in v), largest=max(abs(b - a) for a, b in v), wider=sum(abs(b) > abs(a) for a, b in v), opposite=sum(a * b < 0 for a, b in v))
    if resolved:
        hit = [float(r[resolved[0]]) > 0 or float(r[resolved[1]]) < 0 for r in rows]
        out.update(resolved=sum(hit), resolved_wider=sum(h and abs(b) > abs(a) for h, (a, b) in zip(hit, v)), resolved_narrower=sum(h and abs(b) <= abs(a) for h, (a, b) in zip(hit, v)))
    return out


def numbers(folder):
    R, B = folder / 'results', folder / 'builders'
    out = dict(systems={}, pairs={}, collections={}, metrics={}, decisions={}, budget={}, bands={}, rule={})
    ch = {r['system']: r for r in table(B / 'changes.tsv')}
    for r in table(R / 'systems.tsv'):
        v = {w: float(r[c]) for w, c in STAGE.items()}
        out['systems'][safe(r['system'])] = dict(v, change=v['C'] - v['O'], lo=float(ch[r['system']]['lo']), hi=float(ch[r['system']]['hi']), top10=float(r['top10_kept']), top100=float(r['top100_kept']))
        assert abs(v['C'] - v['O'] - float(ch[r['system']]['change'])) < 1e-3
    P = {k: table(R / f'pairs_{k}.tsv') for k in ('ndcg', 'mrr', 'recall', 'recall100')}
    for r in P['ndcg']:
        a, b = safe(r['first']), safe(r['second'])
        for s, (i, j) in ((1, (a, b)), (-1, (b, a))):
            lo, hi = sorted((s * float(r['doc_lo']), s * float(r['doc_hi'])))
            out['pairs'][f'{i}__{j}'] = dict(**{w: s * float(r[c]) for w, c in STAGE.items()}, change=s * float(r['document_effect']), lo=lo, hi=hi, resolved=int(r['doc_resolved']))
    per = table(R / 'systems_by_dataset.tsv')
    for name in SETS:
        rows = [{w: float(r[c]) for w, c in STAGE.items()} for r in per if r['dataset'] == name]
        pairs = [{w: a[w] - b[w] for w in STAGE} for i, a in enumerate(rows) for b in rows[i + 1:]]
        out['collections'][name] = dict(**{w: mean(r[w] for r in rows) for w in STAGE}, text=effect(pairs, 'R', 'O'), documents=effect(pairs, 'O', 'C'), queries=effect(pairs, 'C', 'F'), all=effect(pairs, 'R', 'F'))
    doc, pro = ('doc_lo', 'doc_hi'), ('protocol_lo', 'protocol_hi')
    for k, rows in P.items():
        out['metrics'][k] = dict(documents=dict(effect(rows, STAGE['O'], STAGE['C'], doc), order_changes=sum(int(r['order_change']) for r in rows)))
        if k != 'recall100':
            out['metrics'][k].update(text=effect(rows, STAGE['R'], STAGE['O'], pro), queries=effect(rows, STAGE['C'], STAGE['F']), all=effect(rows, STAGE['R'], STAGE['F']))
    for r in table(R / 'decisions.tsv'):
        w = {c: k for k, c in STAGE.items()}
        out['decisions'][f"{w[r['decided_on']]}_{w[r['reference']]}_{float(r['min_gain']):g}".replace('.', '_')] = {k: int(r[f'switch_on_{k}']) for k in ('both', 'nano_only', 'reference_only')}
    for r in table(R / 'budget.tsv'):
        out['budget'][safe(r['rule'])] = {k: float(v) for k, v in r.items() if k != 'rule'}
    for r in table(R / 'histograms.tsv'):
        k = int(r['bands_floor'])
        out['bands'][f'B{k}'] = dict(bands=len({k // x for x in range(1, k + 2)}) if k else 1, **{c: int(r[c]) for c in ('pairs', 'winner', 'winner_and_direction')})
    rule = table(B / 'rule.tsv')
    for lists in dict.fromkeys(r['lists'] for r in rule):
        for depth in dict.fromkeys(r['depth'] for r in rule):
            v = [r for r in rule if r['lists'] == lists and r['depth'] == depth]
            assert len(v) == 13
            out['rule'][f'{safe(lists)}_{depth}'] = {c: mean(float(r[c]) for r in v) for c in ('covers_retained', 'pool_kept', 'jaccard')}
    if (R / 'parts.tsv').exists():
        rows = table(R / 'parts.tsv')
        out['parts'] = dict(systems=len({r['system'] for r in rows}), files=len(rows), median=max(float(r['median']) for r in rows), largest=max(float(r['largest']) for r in rows), largest_same_gpu=max(float(r['largest_same_gpu']) for r in rows),
                            mixed_systems=len({r['system'] for r in rows if ',' in r['gpus']}))
        rows = table(R / 'routes.tsv')
        s = {k: mean(float(r['lists_minus_counts']) for r in rows if r['system'] == k) for k in {r['system'] for r in rows}}
        out['routes'] = dict(queries=sum(int(r['queries']) for r in rows), differ=sum(int(r['differ']) for r in rows), largest_system=max(map(abs, s.values())), largest_gap=max(s.values()) - min(s.values()))
    hours = {}
    for x in (folder / 'accounting.txt').read_text(encoding='utf8').split('\n'):
        f = x.split('|')
        gpus = re.search(r'gres/gpu=(\d+)', x)
        if len(f) >= 5 and gpus:
            hours.setdefault(f[1], [0, 0.])
            hours[f[1]][0] += 1
            hours[f[1]][1] += int(gpus[1]) * float(f[3]) / 3600
    out['gpu_hours'] = {k: dict(jobs=n, hours=h) for k, (n, h) in hours.items()} | dict(retrieval=sum(h for k, (n, h) in hours.items() if k.startswith('nb_')))
    return out


class Tables:
    def __init__(self, out):
        self.D = out

    def get(self, path):
        v = self.D
        for k in path.split('.'):
            v = v[k]
        return v

    def n(self, path, d=1, signed=False, pct=False):
        v = self.get(path) * (100 if pct else 1)
        s = f'{v:{"+" if signed else ""},.{d}f}'
        if float(s.replace(',', '')) == 0:
            s = s.lstrip('+-')
        return r'\val{%s}{%s%s%s}' % (s, KEY, path, '|pct' if pct else '')

    def tab(self, cols, head, body, rules=()):
        lines = [r'\begin{tabular}{@{}%s@{}}' % cols, r'\toprule', *head, r'\midrule']
        for i, r in enumerate(body):
            lines.append(' & '.join(r) + r' \\')
            if i in rules:
                lines.append(r'\addlinespace')
        return '\n'.join([*lines, r'\bottomrule', r'\end{tabular}', ''])

    def order(self, w):
        return sorted(NAME, key=lambda s: -self.D['systems'][safe(s)][w])

    def scores(self):
        head = [r'& \multicolumn{4}{c}{nDCG@10} & \multicolumn{2}{c}{Documents restored} & \multicolumn{2}{c}{Own list kept (\%)} \\', r'\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}',
                r'System & released & $O$ & kept queries & all queries & change & 95\% interval & top 10 & top 100 \\']
        body = []
        for s in self.order('F'):
            k = f'systems.{safe(s)}.'
            body.append([NAME[s], *(self.n(k + w) for w in 'ROCF'), self.n(k + 'change', signed=True), '$[$%s, %s$]$' % (self.n(k + 'lo', signed=True), self.n(k + 'hi', signed=True)), self.n(k + 'top10', 0, pct=True), self.n(k + 'top100', 0, pct=True)])
        return self.tab('lrrrrrrrr', head, body)

    def pairs(self):
        """Above the diagonal: lead of the row over the column on O. Below: change of the lead of the column over the row when the documents return."""
        S = self.order('O')
        head = [' & '.join(['System', '', *(str(i + 1) for i in range(len(S)))]) + r' \\']
        body = []
        for i, s in enumerate(S):
            r = [NAME[s], str(i + 1)]
            for j, t in enumerate(S):
                if i == j:
                    r.append('')
                elif i < j:
                    r.append(self.n(f'pairs.{safe(s)}__{safe(t)}.O'))
                else:                                                       # t leads s on O
                    k = f'pairs.{safe(t)}__{safe(s)}.'
                    x = self.n(k + 'change', signed=True)
                    if self.get(k + 'O') * self.get(k + 'C') < 0:
                        x = r'\underline{%s}' % x
                    r.append(r'{\boldmath %s}' % x if self.get(k + 'resolved') else x)
            body.append(r)
        return self.tab('lr' + 'r' * len(S), head, body)

    def collections(self):
        head = [r'& \multicolumn{4}{c}{Mean nDCG@10 of 16 systems} & \multicolumn{4}{c}{Median change of a gap} & \multicolumn{2}{c}{Other order} \\', r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-11}',
                r'Collection & released & $O$ & kept queries & all queries & text & documents & queries & all three & documents & all three \\']
        body = [[SETS[c], *(self.n(f'collections.{c}.{w}') for w in 'ROCF'), *(self.n(f'collections.{c}.{e}.median') for e in ('text', 'documents', 'queries', 'all')),
                 *(self.n(f'collections.{c}.{e}.opposite', 0) for e in ('documents', 'all'))] for c in SETS]
        return self.tab('lrrrrrrrrrr', head, body)

    def metrics(self):
        head = [r'& \multicolumn{2}{c}{Change of a gap} & & \multicolumn{3}{c}{Resolved changes} & \multicolumn{2}{c}{Order} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){5-7}\cmidrule(l){8-9}',
                r'Step and metric & median & largest & Wider & all & wider & narrower & other & resolved \\']
        body, rules = [], []
        for e, label in (('documents', 'Documents'), ('text', 'Text and rules'), ('queries', 'Queries'), ('all', 'All three')):
            for m, name in (('ndcg', 'nDCG@10'), ('mrr', 'MRR@10'), ('recall', 'Recall@10'), ('recall100', 'Recall@100')):
                if e not in self.D['metrics'][m]:
                    continue
                k = f'metrics.{m}.{e}.'
                has = 'resolved' in self.get(k[:-1])
                body.append([f'{label}, {name}', self.n(k + 'median'), self.n(k + 'largest'), self.n(k + 'wider', 0), *((self.n(k + x, 0) for x in ('resolved', 'resolved_wider', 'resolved_narrower')) if has else ('', '', '')),
                             self.n(k + 'opposite', 0), self.n(k + 'order_changes', 0) if e == 'documents' else ''])
            rules.append(len(body) - 1)
        return self.tab('lrrrrrrrr', head, body, rules[:-1])

    def decisions(self):
        head = [r'& \multicolumn{3}{c}{Kept queries, full collections} & \multicolumn{3}{c}{All of BEIR} \\', r'\cmidrule(lr){2-4}\cmidrule(l){5-7}', r'Decided on, minimum gain & both & NanoBEIR only & full only & both & NanoBEIR only & full only \\']
        body = [[f'{label}, {g} point{"" if g == "1" else "s"}', *(self.n(f"decisions.{a}_{b}_{g.replace('.', '_')}.{x}", 0) for b in 'CF' for x in ('both', 'nano_only', 'reference_only'))]
                for a, label in (('R', 'As released'), ('O', '$O$')) for g in ('0.5', '1', '2')]
        return self.tab('lrrrrrr', head, body, (2,))

    def budget(self):
        head = [r'& \multicolumn{2}{c}{Documents encoded} & \multicolumn{3}{c}{Error of a gap} & Decisions \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}', r'Corpus & number & \% & median & 90th percentile & largest & that agree (\%) \\']
        names = {'nano_only': '$O$', 'bm25_100': '$O$ and top 100 of BM25', 'bm25_1000': '$O$ and top 1,000 of BM25', 'both_100': '$O$ and top 100 of BM25 and bge-base', 'both_1000': '$O$ and top 1,000 of BM25 and bge-base'}
        rows = [(k + x, v + y) for x, y in (('', ''), ('_SDM', ', score model')) for k, v in names.items()] + [(f'uniform_{m}', f'$O$ and {m:,} at random') for m in (100, 1000, 10000)]
        assert {k for k, _ in rows} == set(self.D['budget'])
        body = [[v, self.n(f'budget.{k}.documents_encoded', 0), self.n(f'budget.{k}.share_of_corpus', 2, pct=True), *(self.n(f'budget.{k}.{x}_abs_error', 2) for x in ('median', 'p90', 'max')), self.n(f'budget.{k}.decisions_agree', 1, pct=True)] for k, v in rows]
        return self.tab('lrrrrrr', head, body, (4, 9))

    def bands(self):
        body = [[self.n(f'bands.{k}.bands', 0), self.n(f'bands.{k}.winner', 0), self.n(f'bands.{k}.winner_and_direction', 0)] for k in self.D['bands']]
        return self.tab('rrr', [r'Bands & winner & winner and direction \\'], body)

    def rule(self):
        head = [r'& \multicolumn{3}{c}{BM25} & \multicolumn{3}{c}{gte-large} & \multicolumn{3}{c}{Both} \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}', 'Depth' + r' & covered & kept & Jaccard' * 3 + r' \\']
        lists, depths = list(dict.fromkeys(k.rsplit('_', 1)[0] for k in self.D['rule'])), list(dict.fromkeys(k.rsplit('_', 1)[1] for k in self.D['rule']))
        assert lists == ['bm25', 'gte-large', 'both'], lists
        body = [[f'{int(d):,}', *(self.n(f'rule.{x}_{d}.{c}', 2) for x in lists for c in ('covers_retained', 'pool_kept', 'jaccard'))] for d in depths]
        return self.tab('r' + 'r' * 9, head, body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('--tables', type=Path, default=P4 / 'manuscript' / 'tables_nanobeir')
    ap.add_argument('--json', type=Path, default=HERE.parent / 'paper_tables.json')
    a = ap.parse_args()
    out = numbers(a.folder)
    a.json.write_text(json.dumps(out, indent=1), encoding='utf8', newline='\n')
    a.tables.mkdir(parents=True, exist_ok=True)
    T = Tables(out)
    for name in ('scores', 'pairs', 'collections', 'metrics', 'decisions', 'budget', 'bands', 'rule'):
        tex = getattr(T, name)()
        (a.tables / f'{name}.tex').write_text(tex, encoding='utf8', newline='\n')
        print(name, tex.count(r'\val'), 'numbers')
    print({k: out[k] for k in ('parts', 'routes', 'gpu_hours') if k in out})


if __name__ == '__main__':
    main()
