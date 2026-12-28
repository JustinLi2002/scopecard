#!/bin/bash
#SBATCH --job-name=nb_regate
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/nanobeir/logs/regate_%A_%a.log
# The gate again for one held system, with the settings of held/README.md.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SYS=(nomic qwen3-0.6b qwen3-4b e5-mistral)
$P held/explain.py --data $D --out $R/held/runs --system ${SYS[$SLURM_ARRAY_TASK_ID]}
