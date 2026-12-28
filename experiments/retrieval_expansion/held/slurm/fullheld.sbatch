#!/bin/bash
#SBATCH --job-name=nb_fullheld
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/nanobeir/logs/fullheld_%A_%a.log
# One part of the full corpora for one held system, once cleared. A restart resumes from the last checkpoint.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
read -r S PART < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" held/slurm/tasks_held.tsv)
echo "system $S part $PART"
[ -f $R/held/ok/$S ] || { echo "HELD $S: not cleared"; exit 0; }
$P held/repair.py encode --data $D --out $R/runs --system $S --part $PART --pools $R/pools
