#!/bin/bash
#SBATCH --job-name=nb_tokens
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -o /home/anon/nanobeir/logs/tokens_%j.log
# Token ids of every dense system against its own tokenizer files, and e5-mistral before and after the repair. No GPU.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
$P held/tokens.py --data $D --out $R/held/tokens.tsv
