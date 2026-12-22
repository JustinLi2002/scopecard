#!/bin/bash
#SBATCH --job-name=gw_time
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /home/anon/benchscope4/gowalla/logs/timing_%j.log
# Gowalla measured-c, end-to-end timing (design Sections 10 and 15, go criterion 4). Per model:
# two training epochs and one full validation pass, in E1 and in E2; blocked scoring with
# S1-S3 on 2,048 random queries for popularity and an untrained K = 3 model. Writes seconds
# and memory only (timing.json); no metric is computed for output. A failed measurement does
# not stop the others; the job then ends with exit status 1.
set -uo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$PY -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'numpy', numpy.__version__)"
cd /tmp
FAIL=0
for KIND in E1 E2; do
  for K in 0 2 3; do
    $PY -I $W/scripts/train_gowalla.py --target $W/target --kind $KIND --K $K --seed 0 \
      --out $W/runs/timing/train_${KIND}_K${K} --time-epochs 2 || FAIL=1
  done
  for M in popularity random; do
    $PY -I $W/scripts/score_gowalla.py --target $W/target --kind $KIND --mode timing --model $M --K 3 --seed 0 \
      --out $W/runs/timing/score_${KIND}_${M} --users 2048 || FAIL=1
  done
done
echo "timing exit status $FAIL"
[ $FAIL = 0 ] && echo TASK_OK
exit $FAIL
