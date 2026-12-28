#!/bin/bash
#SBATCH --job-name=nb_bm25
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH -o /home/anon/nanobeir/logs/bm25_%A_%a.log
# BM25 on every full corpus, and the diagnosis of how the retained documents were chosen.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
DS=($($P -c "from systems import DATASETS; print(*DATASETS)"))
$P bm25_run.py --data $D --out $R/runs --dataset ${DS[$SLURM_ARRAY_TASK_ID]} --threads 8
