#!/bin/bash
#SBATCH --job-name=nb_gate
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/nanobeir/logs/gate_%A_%a.log
# Every dense system on the four small full corpora, with the task instructions of the published runs.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SYS=($($P -c "from systems import SYSTEMS as s; print(*[k for k in s if s[k]['kind'] == 'dense'])"))
S=${SYS[$SLURM_ARRAY_TASK_ID]}
$P encode.py --data $D --out $R/gate_runs --system $S --gate --groups scifact nfcorpus arguana fiqa
