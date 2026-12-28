#!/bin/bash
#SBATCH --job-name=gm_earlier
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o /home/anon/benchscope4/gowalla_more/logs/earlier_%j.log
# The new analysis program on the real runs of the four earlier models: every number must equal the earlier analyses.
# Writes nothing. Runs before any training, so that a disagreement of the programs shows before GPU time is spent.
set -euo pipefail
R=/home/anon/benchscope4
W=$R/gowalla_more
T=$R/gowalla/target
PY="$R/env/bin/python -I -B"
C=${GM_CODE:?}/gowalla_expansion
O=$R/gowalla
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /tmp
$PY $C/analyze_more.py --earlier --old $O/runs --counts $O/posthoc/counts --target $T --main $O/analysis --posthoc $O/posthoc/analysis
echo TASK_OK
