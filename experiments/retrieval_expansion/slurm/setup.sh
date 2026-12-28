#!/bin/bash
# Environment and downloads. Runs from a private copy of itself (setup.sbatch), or on the login node as a fallback.
set -euo pipefail
R=/home/anon/nanobeir
cd ${NB_CODE:?}
step() { echo "STEP $(date '+%H:%M:%S') $*"; }
step network
for u in https://pypi.org https://download.pytorch.org/whl/cu124/torch/ https://huggingface.co; do
  printf '%s %s\n' "$(curl -sL -m 20 -o /dev/null -w '%{http_code}' $u || echo none)" $u
done
curl -sf -m 30 -o /dev/null https://huggingface.co/api/models/BAAI/bge-base-en-v1.5 || { echo NO_INTERNET; exit 3; }
if [ ! -f $R/venv/COMPLETE ]; then
  step venv; rm -rf $R/venv
  /home/anon/benchscope/env/bin/python -m venv $R/venv
  PIP="$R/venv/bin/python -m pip install --disable-pip-version-check --no-input -q"
  $PIP --upgrade pip
  step torch; $PIP torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  step packages; $PIP transformers==5.27.0 sentence-transformers==6.3.0 bm25s numba pyarrow sentencepiece protobuf huggingface_hub
  $R/venv/bin/python -m pip check || true
  $R/venv/bin/python -m pip freeze > $R/env_freeze.txt
  touch $R/venv/COMPLETE
fi
$R/venv/bin/python - <<'PY'
import importlib.metadata as m, sentence_transformers, bm25s, pyarrow, torch, transformers
print('ENV_OK', ' '.join(f'{p}={m.version(p)}' for p in ('torch', 'transformers', 'sentence-transformers', 'bm25s', 'numpy', 'pyarrow', 'huggingface-hub')), 'cuda', torch.version.cuda)
PY
export HF_HOME=$R/hf
step downloads
for try in 1 2 3; do
  $R/venv/bin/python -B download.py --snap $R/snap && break
  step "download attempt $try stopped"; [ $try = 3 ] && exit 4; sleep 60
done
touch $R/SETUP_DONE
step sizes; du -sh $R/snap $R/hf $R/venv || true
step finished
