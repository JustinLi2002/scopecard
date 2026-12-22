#!/bin/bash
#SBATCH --job-name=gw_runs
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append
#SBATCH -o /home/anon/benchscope4/gowalla/logs/%x_%A_%a.log
# Gowalla measured-c, one E1 or E2 run (design Section 6): line SLURM_ARRAY_TASK_ID + 1 of
# gw_tasks.txt, "kind model K seed". A learned model is trained; then its selected checkpoint,
# or popularity, is scored on every query. gw_conn3.sh submits E1 (tasks 0-15) and E2 (tasks
# 16-31) as two arrays and sets job name and wall time.
# A finished task leaves the file DONE in its folder and does nothing when it runs again. One
# that was cut off (wall time, node failure) continues from state.pt. gw_conn3.sh therefore
# submits each array again behind itself, and continuing a run needs no further connection.
set -euo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
read -r KIND MODEL K SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $W/scripts/hpc/gw_tasks.txt)
D=$W/runs/$KIND/${MODEL}_s$SEED
echo "task $SLURM_ARRAY_TASK_ID: $KIND $MODEL K=$K seed $SEED on $(hostname), $(date)"
if [ -f $D/DONE ]; then
  echo "finished before, nothing to do"
  echo TASK_OK
  exit 0
fi
# a node without a working GPU must not fail one task after another within seconds
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { sleep 600; exit 1; }
mkdir -p $D
cd /tmp
SOURCE=popularity
if [ $MODEL != popularity ]; then
  $PY -I $W/scripts/train_gowalla.py --target $W/target --kind $KIND --K $K --seed $SEED --out $D
  SOURCE="run --run $D"
fi
$PY -I $W/scripts/score_gowalla.py --target $W/target --kind $KIND --mode full --model $SOURCE --out $D/score
date > $D/DONE
echo TASK_OK
