#!/bin/bash
#SBATCH --job-name=gw_check2
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /home/anon/benchscope4/gowalla/logs/checks2_%j.log
# Gowalla measured-c, checks of the final code; the E1 and E2 arrays start only if they pass
# (gw_conn3.sh). score_gowalla.py changed by one line after connection 1, because scoring a
# trained K = 0 checkpoint stopped with an error. With the version that will score the runs:
#   1. the toy tests (test_gowalla_toy.py), in the environment of the runs. Some of them compare
#      rankings of scores computed in two ways, which float rounding can flip in a near tie, so
#      a failure counts only if it repeats with other MKL kernels (MKL_CBWR); an error in the
#      code repeats;
#   2. go criterion 3 of the design's Section 15 again, as in gw_checks.sbatch;
#   3. the path of a production run at full size, for K = 0 in E1 and E2: ten training epochs,
#      then the selected checkpoint scored. These two short runs enter no estimand; their
#      training output stays in runs/checks2 and is not printed here.
# Writes pass/fail and seconds.
set -uo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
C=$W/runs/checks2
mkdir -p $C
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /tmp
FAIL=0
$PY -I -W ignore $W/scripts/test_gowalla_toy.py ||
  MKL_CBWR=COMPATIBLE $PY -I -W ignore $W/scripts/test_gowalla_toy.py || FAIL=1
for KIND in E1 E2; do
  for M in popularity random; do
    $PY -I $W/scripts/score_gowalla.py --target $W/target --kind $KIND --mode brute --model $M --K 3 --seed 0 \
      --out $C/brute_${KIND}_${M} --users 500 || FAIL=1
  done
  $PY -I $W/scripts/score_gowalla.py --target $W/target --kind $KIND --mode full --model random --K 3 --seed 0 \
    --out $C/full_${KIND}_random || FAIL=1
  $PY -I $W/scripts/train_gowalla.py --target $W/target --kind $KIND --K 0 --seed 0 --epochs 10 \
    --out $C/short_${KIND}_K0 > $C/short_${KIND}_K0.log 2>&1 || { echo "short $KIND run: FAIL, see $C/short_${KIND}_K0.log"; FAIL=1; }
  $PY -I $W/scripts/score_gowalla.py --target $W/target --kind $KIND --mode full --model run --run $C/short_${KIND}_K0 \
    --out $C/short_${KIND}_K0/score || FAIL=1
done
echo "checks exit status $FAIL"
[ $FAIL = 0 ] && echo TASK_OK
exit $FAIL
