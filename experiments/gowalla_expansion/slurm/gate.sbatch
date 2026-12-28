#!/bin/bash
#SBATCH --job-name=gm_gate
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/benchscope4/gowalla_more/logs/gate_%A_%a.log
# Reproduction of the published values on the release: SimpleX with seed 0 (task 0) and BSPM-EM (task 1).
set -euo pipefail
R=/home/anon/benchscope4
W=$R/gowalla_more
T=$R/gowalla/target
PY="$R/env/bin/python -I -B"
C=${GM_CODE:?}/gowalla_expansion
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { sleep 600; exit 1; }
cd /tmp
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  $PY $C/train_simplex.py --target $T --kind gate --seed 0 --out $W/runs/gate/simplex_s0
else
  $PY $C/fit_bspm.py --target $T --kind gate --out $W/runs/gate/bspm_s0
fi
echo TASK_OK
