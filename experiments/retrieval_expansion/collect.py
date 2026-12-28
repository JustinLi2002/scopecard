"""Merge shard outputs, build pools, and check small datasets against published MTEB scores.

python collect.py merge --runs RUNS --out MERGED
python collect.py pools --merged MERGED --out POOLS
python collect.py gate --data DATA --merged GATE_MERGED --published published_mteb.json --ok GATE_OK
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics import all_metrics
from scorer import merge_shards
from systems import DATASETS, POOL_BUILDERS, SYSTEMS


def split_state(npz, name):
    return {k.split('/', 1)[1]: npz[k] for k in npz.files if k.startswith(name + '/')}


def merge(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    parts = defaultdict(list)
    for p in sorted(runs.glob('*.npz')):
        if '.ckpt' in p.name or '.tmp' in p.name:
            continue
        z = np.load(p)
        for name in {k.split('/', 1)[0] for k in z.files if '/' in k}:
            parts[(p.name.split('__')[0], name)].append((p, z))
    report = []
    for (system, name), files in sorted(parts.items()):
        if system != 'bm25':
            shards = sorted(p.name.rsplit('__', 1)[1].split('.')[0] for p, _ in files)
            n = int(shards[0].split('of')[1])
            if shards != [f'{i:03d}of{n:03d}' for i in range(n)]:
                report.append(f'INCOMPLETE {system} {name}: {len(shards)} of {n}')
                continue
        states = [split_state(z, name) for _, z in files]
        m = merge_shards(states)
        np.savez_compressed(out / f'{system}__{name}.npz', **m)
        report.append(f'{system} {name} merged from {len(states)}')
    print('\n'.join(report))


def pools(merged, out, depths=(100, 1000)):
    """Per dataset, the union over the Nano queries of the top documents of BM25 alone and of BM25 and bge-base."""
    out.mkdir(parents=True, exist_ok=True)
    for name in DATASETS:
        files = [merged / f'{s}__{name}.npz' for s in POOL_BUILDERS]
        if not all(f.exists() for f in files):
            print('missing pool builder for', name)
            continue
        states = [np.load(f) for f in files]
        tops = [np.where(np.isfinite(z['top_s']), z['top_i'], -1) for z in states]
        lists = {}
        for k in depths:
            for label, t in (('bm25', tops[:1]), ('both', tops)):
                x = np.concatenate([a[:, :k].ravel() for a in t])
                lists[f'{label}_{k}'] = np.unique(x[x >= 0]).astype(np.int64)
        np.savez_compressed(out / f'{name}.npz', **lists)
        print(name, 'pool sizes', {k: len(v) for k, v in lists.items()})


def gate(data, merged, published, ok):
    """Marks a system as cleared (an empty file in ok) when every published value (at least three) is within one point."""
    pub = json.loads(published.read_text(encoding='utf8'))
    ok.mkdir(parents=True, exist_ok=True)
    bad = 0
    print('system dataset ours published difference')
    for system in SYSTEMS:
        todo, within = pub.get(system, {}), []
        for name, task in (('NanoSciFact', 'SciFact'), ('NanoNFCorpus', 'NFCorpus'), ('NanoArguAna', 'ArguAna'), ('NanoFiQA2018', 'FiQA2018')):
            f = merged / f'{system}__{name}.npz'
            if not f.exists():
                continue
            j = json.loads((data / f'{name}.json').read_text(encoding='utf8'))
            rel = [{int(d): float(g) for d, g in q['rel'].items()} for q in j['queries']]
            idrank = np.load(data / j['group'] / 'idrank.npy')
            ours = 100 * np.mean([m['ndcg'] for m in all_metrics(np.load(f), rel, idrank, [q['gone'] for q in j['queries']])])
            want = todo.get(task)
            diff = '' if want is None else f'{ours - want:+.2f}'
            flag = '' if want is None or abs(ours - want) <= 1 else '  CHECK'
            if want is not None:
                within.append(not flag)
            print(f'{system} {task} {ours:.2f} {want} {diff}{flag}')
        if len(within) == len(todo) >= 3 and all(within):
            (ok / system).touch()
        elif within:
            bad += 1
            print(f'HELD {system}')
    print('systems to explain:', bad)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('merge'); p.add_argument('--runs', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('pools'); p.add_argument('--merged', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('gate'); p.add_argument('--data', type=Path, required=True); p.add_argument('--merged', type=Path, required=True); p.add_argument('--published', type=Path, required=True); p.add_argument('--ok', type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == 'merge':
        merge(a.runs, a.out)
    elif a.cmd == 'pools':
        pools(a.merged, a.out)
    else:
        gate(a.data, a.merged, a.published, a.ok)


if __name__ == '__main__':
    main()
