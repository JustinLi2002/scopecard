#!/bin/bash
#SBATCH --job-name=nb_full
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/nanobeir/logs/full_%A_%a.log
# One part of the full corpora for one system. A restart skips finished corpora and resumes from the last checkpoint.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
STEP=${NB_STEP:-1}
for L in $(seq $((SLURM_ARRAY_TASK_ID * STEP + 1)) $((SLURM_ARRAY_TASK_ID * STEP + STEP))); do
  read -r S PART < <(sed -n "${L}p" ${NB_TASKS:?}) || continue
  echo "system $S part $PART"
  [ -f $R/gate_ok/$S ] || { echo "HELD $S: not cleared by the gate"; continue; }
  $P encode.py --data $D --out $R/runs --system $S --part $PART ${NB_POOLS:+--pools $NB_POOLS}
done
