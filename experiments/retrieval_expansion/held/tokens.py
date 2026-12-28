"""Does every dense system get the token ids that its own files ask for? Tokenizers only, no weights.

python tokens.py --data DATA --out FILE
The gate allows one point, so it cannot rule out a small loading fault in the systems it cleared. Reference: tokenizer.json
read directly, plus the start and end tokens that tokenizer_config.json asks for. Texts: all queries and the first
documents of every corpus. Stops only if the repaired e5-mistral tokenizer does not end every text with </s>.
"""
import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

import repair
from systems import SYSTEMS


def rows_of(name, tok, want, texts, note):
    ours = tok(texts)['input_ids']
    differ = [i for i, (x, y) in enumerate(zip(ours, want)) if x != y]
    ends = tok.convert_ids_to_tokens(tok('a test')['input_ids'])
    r = dict(system=name, tokenizer=type(tok).__name__, state=note, texts=len(texts), differ=len(differ), a_test=' '.join(ends))
    if differ:
        i = differ[0]
        j = next((j for j, (x, y) in enumerate(zip(ours[i], want[i])) if x != y), min(len(ours[i]), len(want[i])))
        r['first_difference'] = f'text {i}, token {j}: {tok.convert_ids_to_tokens(ours[i][j:j + 4])} instead of {tok.convert_ids_to_tokens(want[i][j:j + 4])}'
    return r, ours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--docs', type=int, default=300, help='documents per corpus')
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoProcessor
    texts = [q['text'] for p in sorted(a.data.glob('Nano*.json')) for q in json.loads(p.read_text(encoding='utf8'))['queries'][:2000]]
    for p in sorted(a.data.glob('*/docs.parquet')):
        texts += pq.ParquetFile(p).read_row_group(0, columns=['text'])['text'].to_pylist()[:a.docs]
    table, bad = [], False
    for name, s in SYSTEMS.items():
        if s['kind'] != 'dense':
            continue
        kw = dict(revision=s['revision'], local_files_only=True)
        try:
            tok = AutoProcessor.from_pretrained(s['repo'], **kw)     # as Sentence Transformers 6.3 loads it
            raw = Tokenizer.from_file(hf_hub_download(s['repo'], 'tokenizer.json', **kw))
            raw.no_truncation()
            raw.no_padding()
            cfg = json.loads(Path(hf_hub_download(s['repo'], 'tokenizer_config.json', **kw)).read_text(encoding='utf8'))
        except Exception as e:                                       # reported, and the other systems go on
            table.append(dict(system=name, state=f'not checked: {type(e).__name__}: {str(e)[:120]}'))
            bad |= name == 'e5-mistral'
            continue
        want = [e.ids for e in raw.encode_batch(texts)]
        if cfg.get('add_bos_token'):
            want = [w if w[:1] == [tok.bos_token_id] else [tok.bos_token_id] + w for w in want]
        if cfg.get('add_eos_token'):
            want = [w if w[-1:] == [tok.eos_token_id] else w + [tok.eos_token_id] for w in want]
        table.append(rows_of(name, tok, want, texts, 'as loaded')[0])
        if name == 'e5-mistral':
            repair.restore(tok)
            r, ours = rows_of(name, tok, want, texts, 'repaired')
            table.append(r)
            bad |= any(x[:1] != [repair.BOS] or x[-1:] != [repair.EOS] for x in ours)
    cols = ('system', 'tokenizer', 'state', 'texts', 'differ', 'a_test', 'first_difference')
    with a.out.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter='\t', lineterminator='\n', restval='')
        w.writeheader()
        w.writerows(table)
    for r in table:
        print('TOKENS', *(f'{k}={r[k]!r}' if k in ('a_test', 'first_difference') else r[k] for k in cols if k in r))
    if bad:
        raise SystemExit('the repaired e5-mistral tokenizer is not right: the gate is not run again')
    print('TOKENS_OK')


if __name__ == '__main__':
    main()
