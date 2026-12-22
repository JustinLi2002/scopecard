#!/bin/bash
#SBATCH --job-name=gw_local
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=16-31
#SBATCH -o /home/anon/benchscope4/gowalla/logs/local_%A_%a.log
# Gowalla, post hoc analysis (GOWALLA_POSTHOC_20261211.md): the counts of one E2 run, line
# SLURM_ARRAY_TASK_ID + 1 of gw_tasks.txt, on the nearby candidates by degree class. CPU only;
# reads the selected checkpoint and the counts of the main scoring, changes neither.
# A finished task does nothing when it runs again (meta.json is written last).
set -euo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
read -r KIND MODEL K SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $W/scripts/hpc/gw_tasks.txt)
[ "$KIND" = E2 ] || { echo "task $SLURM_ARRAY_TASK_ID is not an E2 run"; exit 1; }
RUN=${MODEL}_s$SEED
D=$W/posthoc/counts/$RUN
echo "task $SLURM_ARRAY_TASK_ID: $RUN on $(hostname), $(date)"
if [ -f $D/meta.json ]; then
  echo "finished before, nothing to do"
  echo TASK_OK
  exit 0
fi
cd /tmp
$PY -I $W/scripts/count_gowalla_local.py --target $W/target --run $W/runs/E2/$RUN --out $D --threads $SLURM_CPUS_PER_TASK
echo TASK_OK
