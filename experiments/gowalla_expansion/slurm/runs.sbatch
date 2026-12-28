#!/bin/bash
#SBATCH --job-name=gm_runs
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append
#SBATCH -o /home/anon/benchscope4/gowalla_more/logs/runs_%A_%a.log
# One E1 or E2 run: line SLURM_ARRAY_TASK_ID + 1 of tasks.tsv, "kind model seed". Training or factors, then the scorer's
# checks on 200 random users, then the full scoring. A finished task ends at once and a SimpleX run that was cut off
# goes on from its last saved epoch; the array is therefore submitted a second time behind itself.
set -euo pipefail
R=/home/anon/benchscope4
W=$R/gowalla_more
T=$R/gowalla/target
PY="$R/env/bin/python -I -B"
C=${GM_CODE:?}/gowalla_expansion
read -r KIND MODEL SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $C/slurm/tasks.tsv)
D=$W/runs/$KIND/${MODEL}_s$SEED
echo "task $SLURM_ARRAY_TASK_ID: $KIND $MODEL seed $SEED on $(hostname), $(date)"
if [ -f $D/DONE ]; then echo "finished before, nothing to do"; echo TASK_OK; exit 0; fi
# a node without a working GPU must not fail one task after another within seconds
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { sleep 600; exit 1; }
mkdir -p $D
cd /tmp
if [ $MODEL = simplex ]; then
  $PY $C/train_simplex.py --target $T --kind $KIND --seed $SEED --out $D
else
  $PY $C/fit_bspm.py --target $T --kind $KIND --out $D
fi
for MODE in brute full; do
  $PY $C/score_more.py --target $T --kind $KIND --mode $MODE --model $MODEL --run $D --out $D/score
done
date > $D/DONE
echo TASK_OK
