#!/bin/bash
#SBATCH --job-name=nb_timing
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -o /home/anon/nanobeir/logs/timing_%A_%a.log
# Every dense system: load it, check it on three made-up questions, time 100,000 MSMARCO passages. Writes no scores.
set -euo pipefail
R=/home/anon/nanobeir
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd ${NB_CODE:?}
SYS=($($R/venv/bin/python -B -c "from systems import SYSTEMS as s; print(*[k for k in s if s[k]['kind'] == 'dense'])"))
echo "system ${SYS[$SLURM_ARRAY_TASK_ID]} (${#SYS[@]} dense systems)"
$R/venv/bin/python -B encode.py --data $R/data --out $R/timing --system ${SYS[$SLURM_ARRAY_TASK_ID]} --groups msmarco --limit-docs 100000
