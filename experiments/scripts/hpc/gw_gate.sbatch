#!/bin/bash
#SBATCH --job-name=gw_gate
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o /home/anon/benchscope4/gowalla/logs/gate_%A_%a.log
# Gowalla measured-c, reproduction gate (design Section 6, go criterion 2): seed-0 LightGCN
# with K = 3 (array task 0) and K = 2 (task 1) on the release's full training file under the
# official protocol (test every 20 epochs, patience 5, at most 1,000 epochs). Pass: best test
# Recall@20 within 0.005 of 0.1823 (K = 3) and 0.1777 (K = 2). These two runs are the only ones
# that see the test set during training; their checkpoints enter no estimand. Resumable.
set -euo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
K=$([ "$SLURM_ARRAY_TASK_ID" = 0 ] && echo 3 || echo 2)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "gate K=$K seed 0"
cd /tmp
$PY -I $W/scripts/train_gowalla.py --target $W/target --kind gate --K $K --seed 0 --out $W/runs/gate/K$K
echo TASK_OK
