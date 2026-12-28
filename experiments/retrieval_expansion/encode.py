"""Encode one part of the corpora with one dense system and write exact counts for every dataset on them.

python encode.py --data DATA --out OUT --system bge-base --part 0/8 [--groups msmarco ...] [--pools POOLS] [--limit-docs N]
Restarts skip finished corpora and resume from the last checkpoint.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from scorer import State
from systems import SYSTEMS

GATE_PROMPTS = {     # task instructions used by the published MTEB runs of instruction models (gate only)
    'NanoSciFact': 'Given a scientific claim, retrieve documents that support or refute the claim',
    'NanoNFCorpus': 'Given a question, retrieve relevant documents that best answer the question',
    'NanoArguAna': 'Given a claim, find documents that refute the claim',
    'NanoFiQA2018': 'Given a financial question, retrieve user replies that best answer the question',
}


def load_model(system, device):
    from sentence_transformers import SentenceTransformer
    s = SYSTEMS[system]
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}[s['dtype']] if device == 'cuda' else torch.float32
    m = SentenceTransformer(s['repo'], revision=s['revision'], device=device, trust_remote_code=False,
                            model_kwargs=dict(dtype=dtype), local_files_only=True)
    m.max_seq_length = min(s['max_len'], m.max_seq_length or s['max_len'])
    return m


def embed(model, system, texts, prefix, tokens=None):
    """Unit vectors in input order. Batches hold texts of similar length within a token budget."""
    s = SYSTEMS[system]
    tokens = tokens or s['tokens']
    order = np.argsort([-len(t) for t in texts], kind='stable')
    out = None
    i = 0
    while i < len(order):
        est = min(s['max_len'], max(8, (len(prefix) + len(texts[order[i]])) // 3 + 8))
        n = max(1, min(1024, tokens // est))
        batch = order[i:i + n]
        try:
            e = model.encode([texts[j] for j in batch], batch_size=n, prompt=prefix, normalize_embeddings=True,
                             convert_to_tensor=True, show_progress_bar=False).float()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            tokens //= 2
            if tokens < s['max_len']:
                raise
            continue
        if out is None:
            out = torch.empty((len(texts), e.shape[1]), device=e.device)
        out[torch.as_tensor(batch, device=e.device)] = e
        i += n
    return torch.nn.functional.normalize(out, dim=1)


def sanity(model, system):
    """Three made-up questions, each of which must be closest to its own passage. Catches weights that did not load."""
    q = ['how do plants make food from light', 'who painted the ceiling of the Sistine Chapel', 'what causes ocean tides']
    d = ['Photosynthesis lets plants turn sunlight, water and carbon dioxide into sugar.',
         'Michelangelo painted the ceiling of the Sistine Chapel between 1508 and 1512.',
         'Tides rise and fall mainly because of the gravity of the Moon and the Sun.']
    S = (embed(model, system, q, SYSTEMS[system]['query']) @ embed(model, system, d, SYSTEMS[system]['doc']).T).cpu()
    off = (S.sum() - S.trace()) / 6
    print('SANITY', system, 'ok' if S.argmax(1).tolist() == [0, 1, 2] else 'WRONG', f'own {S.trace() / 3:.3f} other {off:.3f}', flush=True)


def datasets_of(data, group):
    names = []
    for p in sorted(data.glob('Nano*.json')):
        j = json.loads(p.read_text(encoding='utf8'))
        if j['group'] == group:
            names.append((p.stem, j))
    return names


def read_docs(data, group, idx):
    f = pq.ParquetFile(data / group / 'docs.parquet')
    idx = np.asarray(sorted(idx))
    out, start = {}, 0
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        want = idx[(idx >= start) & (idx < start + n)]
        if len(want):
            col = f.read_row_group(g, columns=['text'])['text']
            for j in want:
                out[int(j)] = col[int(j - start)].as_py()
        start += n
    return out


def run(model, a, group, k, n, device):
    """Score shard k of n of one corpus for every dataset on it. Resumes from its last checkpoint."""
    s = SYSTEMS[a.system]
    tag = f'{a.system}__{group}__{k:03d}of{n:03d}'
    if (a.out / (tag + '.npz')).exists():
        print('already complete', tag, flush=True)
        return
    t0 = time.time()
    data = [(name, j) for name, j in datasets_of(a.data, group) if not a.only or name in a.only]
    f = pq.ParquetFile(a.data / group / 'docs.parquet')
    rows = [f.metadata.row_group(g).num_rows for g in range(f.num_row_groups)]
    starts = np.concatenate([[0], np.cumsum(rows)])
    groups = [g for g in range(f.num_row_groups) if g % n == k]
    idrank = np.load(a.data / group / 'idrank.npy')
    states, Q = {}, {}
    for name, j in data:
        z = np.load(a.data / f'{name}.npz')
        in_O = np.unpackbits(z['in_O'], count=int(z['n_docs'])).astype(bool)
        queries = j['queries']
        prefix = s['query']
        if a.gate and prefix.startswith('Instruct:'):
            prefix = f'Instruct: {GATE_PROMPTS[name]}\nQuery:' + (' ' if prefix.endswith(' ') else '')
        Q[name] = embed(model, a.system, [q['text'] for q in queries], prefix)
        rel = [{int(d): float(g) for d, g in q['rel'].items()} for q in queries[:j['nano']]]
        record = z['sample']
        if a.pools is not None:
            record = np.union1d(record, np.load(a.pools / f'{name}.npz')['both_1000'])
        st = State(np.arange(j['nano']), len(queries), rel, in_O, idrank, record, [q['own'] for q in queries], z['absent'], device=device)
        texts = read_docs(a.data, group, st.pair_doc.unique().cpu().numpy())
        docs = sorted(texts)
        E = embed(model, a.system, [texts[d] for d in docs], s['doc'])
        pos = {d: i for i, d in enumerate(docs)}
        e = E[[pos[int(d)] for d in st.pair_doc.cpu().numpy()]]
        st.set_thresholds((Q[name][st.pair_q] * e).sum(1))
        states[name] = st
    ck = a.out / (tag + '.ckpt.npz')
    first = 0
    if ck.exists():
        with np.load(ck, allow_pickle=False) as z:
            first = int(z['next'])
            for name in states:
                states[name].load({key.split('/', 1)[1]: z[key] for key in z.files if key.startswith(name + '/')})
        print('resumed', tag, 'at', first, 'of', len(groups), flush=True)
    seen = 0
    t1 = saved = time.time()
    for c, g in enumerate(groups):
        if c < first:
            continue
        texts = f.read_row_group(g, columns=['text'])['text'].to_pylist()
        E = embed(model, a.system, texts, s['doc'])
        for name, st in states.items():
            q = Q[name]
            st.update(int(starts[g]), q[:len(st.nano_rows)] @ E.T, ((r, q[r:r + 4096] @ E.T) for r in range(0, len(q), 4096)))
        seen += len(texts)
        rate = seen / (time.time() - t1)
        print(f'{tag} {c + 1}/{len(groups)} row groups, {rate:.0f} docs/s', flush=True)
        if a.limit_docs and seen >= a.limit_docs:
            print(f'TIMING {a.system} {rate:.1f} docs/s, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, '
                  f'{torch.cuda.get_device_name() if device == "cuda" else device}')
            return
        if (c + 1) % a.every == 0 or c + 1 == len(groups) or time.time() - saved > 900:
            saved = time.time()
            save(a.out / (tag + ('.npz' if c + 1 == len(groups) else '.ckpt.npz')), states,
                 dict(next=c + 1, system=a.system, group=group, shard=f'{k}/{n}', docs=int(sum(rows[g] for g in groups)), gate=a.gate))
    if ck.exists():
        ck.unlink()
    meta = dict(system=a.system, repo=s['repo'], revision=s['revision'], group=group, shard=f'{k}/{n}', gate=a.gate,
                seconds=round(time.time() - t0, 1), docs_per_second=round(seen / max(time.time() - t1, 1e-9), 1),
                device=torch.cuda.get_device_name() if device == 'cuda' else device, torch=torch.__version__,
                job=os.environ.get('SLURM_JOB_ID', ''))
    (a.out / (tag + '.json')).write_text(json.dumps(meta, indent=1))
    print('done', tag, meta['seconds'], 's', flush=True)


def shards(data, groups, k, n):
    """Part k of n of the listed corpora. A corpus with fewer than n row groups is split into that many shards."""
    for group in groups:
        m = min(n, pq.ParquetFile(data / group / 'docs.parquet').num_row_groups)
        if k < m:
            yield group, k, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--system', required=True)
    ap.add_argument('--groups', nargs='*', help='corpora (default: all, largest first)')
    ap.add_argument('--part', default='0/1', help='k/n: this job takes shard k of every corpus')
    ap.add_argument('--pools', type=Path)
    ap.add_argument('--only', nargs='*', help='datasets to score (default: all on this corpus)')
    ap.add_argument('--gate', action='store_true', help='use the task instructions of the published runs')
    ap.add_argument('--limit-docs', type=int, default=0, help='timing runs only')
    ap.add_argument('--every', type=int, default=10, help='row groups between checkpoints')
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    k, n = map(int, a.part.split('/'))
    a.out.mkdir(parents=True, exist_ok=True)
    groups = a.groups or sorted((p.parent.name for p in a.data.glob('*/docs.parquet')), key=lambda g: -pq.ParquetFile(a.data / g / 'docs.parquet').metadata.num_rows)
    model = load_model(a.system, device)
    if a.limit_docs:
        sanity(model, a.system)
    for group, i, m in shards(a.data, groups, k, n):
        run(model, a, group, i, m, device)
    print('PART COMPLETE', a.system, a.part)


def save(path, states, extra):
    d = {f'{name}/{key}': v for name, st in states.items() for key, v in st.dump().items()}
    d.update({k: np.asarray(v) for k, v in extra.items()})
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **d)
    os.replace(tmp, path)


if __name__ == '__main__':
    main()
