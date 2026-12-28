"""Download the pinned BEIR and NanoBEIR snapshots and the model weights from Hugging Face.

python download.py --snap SNAPSHOTS [--no-models]      (models go to the cache under HF_HOME)
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import list_repo_files, snapshot_download

from systems import SYSTEMS

SKIP = ['*.onnx', '*.onnx_data', 'onnx/*', 'openvino/*', '*.h5', '*.msgpack', '*.ot', 'flax*', 'tf_model*', '*.gguf', 'imgs/*', '*.png', '*.jpg']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snap', type=Path, required=True)
    ap.add_argument('--no-models', action='store_true')
    a = ap.parse_args()
    revisions = json.loads(Path(__file__).with_name('dataset_revisions.json').read_text(encoding='utf8'))
    for repo, rev in revisions.items():
        snapshot_download(repo, repo_type='dataset', revision=rev, local_dir=a.snap / repo.replace('/', '__'), allow_patterns=['*.parquet', '*.tsv'])
        print('dataset', repo, rev[:10], flush=True)
    if a.no_models:
        return
    for name, s in SYSTEMS.items():
        if s['kind'] != 'dense':
            continue
        files = list_repo_files(s['repo'], revision=s['revision'])
        skip = SKIP + (['*.bin'] if any(f.endswith('.safetensors') for f in files) else [])
        path = snapshot_download(s['repo'], revision=s['revision'], ignore_patterns=skip)
        size = sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file()) / 1e9
        print('model', name, s['repo'], s['revision'][:10], f'{size:.1f} GB', flush=True)
    print('DOWNLOADS_OK')


if __name__ == '__main__':
    main()
