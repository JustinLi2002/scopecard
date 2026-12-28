"""Run a program of the study with the end-of-sequence token of e5-mistral restored.

The configuration of e5-mistral-7b-instruct asks for </s> after every text (add_eos_token), and the model pools the last
token. Transformers 5.27 ignores this key when the repository has a tokenizer.json, whose template adds only <s>, so the
vectors of the first gate came from the wrong token. The locked programs stay as they are: this file wraps their
load_model and calls their main(). Every other system is loaded exactly as before.

python repair.py encode --data ...      python repair.py released --hf ...
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import encode

BOS, EOS = 1, 2                                                     # <s> and </s>
locked_load = encode.load_model


def restore(tokenizer):
    tokenizer.add_bos_token = True
    tokenizer.add_eos_token = True


def load_model(system, device):
    m = locked_load(system, device)
    if system == 'e5-mistral':
        t = m[0].tokenizer                                          # the object that encode() uses
        before = t('a test')['input_ids']
        restore(t)
        f = m.preprocess(['a test', 'a long text ' * 9000])         # the function that encode() calls
        for ids, mask in zip(f['input_ids'].tolist(), f['attention_mask'].tolist()):
            ids = [i for i, k in zip(ids, mask) if k]
            assert ids[0] == BOS and ids[-1] == EOS and ids.count(EOS) == 1 and len(ids) <= m.max_seq_length, ids[-5:]
        assert len(ids) == m.max_seq_length, 'the long text was not cut at the limit'
        print('e5-mistral, "a test" as loaded', before, 'repaired', t('a test')['input_ids'], 'limit', m.max_seq_length, flush=True)
    return m


encode.load_model = load_model

if __name__ == '__main__':
    sys.argv = sys.argv[1:]
    importlib.import_module(sys.argv[0]).main()
