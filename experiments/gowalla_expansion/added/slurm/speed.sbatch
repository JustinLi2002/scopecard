#!/bin/bash
#SBATCH --job-name=gm_speed
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/benchscope4/gowalla_more/logs/speed_%j.log
# slurm/speed.sbatch with the corrected test (GOWALLA_EXPANSION_DESIGN.md, Section 10, entry 1). Everything else is the same.
set -euo pipefail
R=/home/anon/benchscope4
W=$R/gowalla_more
T=$R/gowalla/target
PY="$R/env/bin/python -I -B"
C=${GM_CODE:?}/gowalla_expansion
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { sleep 600; exit 1; }
cd /tmp
$PY $C/added/test_more_gpu.py --threads 8 --device cuda --only simplex bspm factors chain
for KIND in gate E2; do
  $PY $C/train_simplex.py --target $T --kind $KIND --seed 0 --out $W/timing/$KIND --time-batches 200
done
echo TASK_OK
