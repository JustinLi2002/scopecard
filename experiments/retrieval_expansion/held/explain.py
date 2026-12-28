"""The gate again for the systems it held, with the settings listed in README.md.

python explain.py --data DATA --out OUT --system qwen3-4b
Writes OUT/<setting>/ in the format of encode.py, so that collect.py merges and checks it like the first gate.
"""
import argparse
import gc
from pathlib import Path

import torch

import repair                                                       # restores the end-of-sequence token of e5-mistral
import encode
from systems import SYSTEMS

CORPORA = ('scifact', 'nfcorpus', 'arguana', 'fiqa')
QWEN = dict(max_len=8192, arguana_doc='Instruct: ' + encode.GATE_PROMPTS['NanoArguAna'] + '\nQuery:')
SETTINGS = {                                                        # what differs from the study's settings
    'nomic': {'published': dict(max_len=8192, query='query: ', doc='passage: ', corpora=('arguana',), centre=True)},
    'qwen3-0.6b': {'published': QWEN, 'published_fp16': dict(QWEN, dtype='fp16')},
    'qwen3-4b': {'published': QWEN, 'published_fp16': dict(QWEN, dtype='fp16')},
    'e5-mistral': {'study': {}, 'published': dict(max_len=4096)},
}
plain_embed = encode.embed


def centred_embed(*args, **kw):
    """Subtract each vector's mean before normalizing, like the layer norm in MTEB's wrapper for nomic."""
    e = plain_embed(*args, **kw)
    return torch.nn.functional.normalize(e - e.mean(1, keepdim=True), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--system', choices=SETTINGS, required=True)
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    locked = dict(SYSTEMS[a.system])
    for setting, change in SETTINGS[a.system].items():
        change = dict(change)
        corpora, centre = change.pop('corpora', CORPORA), change.pop('centre', False)
        arguana_doc = change.pop('arguana_doc', None)
        s = SYSTEMS[a.system] = {**locked, **change}
        encode.embed = centred_embed if centre else plain_embed
        model = encode.load_model(a.system, device)
        print(f'SETTING {a.system} {setting}: limit {model.max_seq_length} tokens, {s["dtype"]}, changed {change}, centred {centre}, '
              f'ArguAna document prefix {arguana_doc!r}', flush=True)
        b = argparse.Namespace(data=a.data, out=a.out / setting, system=a.system, gate=True, pools=None, only=None, limit_docs=0, every=10)
        b.out.mkdir(parents=True, exist_ok=True)
        for group in corpora:
            s['doc'] = arguana_doc if arguana_doc and group == 'arguana' else {**locked, **change}['doc']
            encode.run(model, b, group, 0, 1, device)
        del model
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
    print('EXPLAIN COMPLETE', a.system)


if __name__ == '__main__':
    main()
