#!/bin/bash
#SBATCH --job-name=gw_check
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /home/anon/benchscope4/gowalla/logs/checks_%j.log
# Gowalla measured-c, scorer checks (design Section 15, go criterion 3): blocked counts and
# top-20 lists against direct comparison on 500 random queries, for popularity (massive ties)
# and an untrained K = 3 model, in E1 and E2; the exact integer decomposition; two constructed
# exact ties at rank 20; then a full scoring of the untrained K = 3 model in E1 and E2, which
# checks the O-prefix property (Recall@20 and NDCG@20 over C never above O) for every user
# and gives the full scoring time. Writes pass/fail and seconds; no metric of a trained model.
set -uo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /tmp
FAIL=0
for KIND in E1 E2; do
  for M in popularity random; do
    $PY -I $W/scripts/score_gowalla.py --target $W/target --kind $KIND --mode brute --model $M --K 3 --seed 0 \
      --out $W/runs/checks/brute_${KIND}_${M} --users 500 || FAIL=1
  done
  $PY -I $W/scripts/score_gowalla.py --target $W/target --kind $KIND --mode full --model random --K 3 --seed 0 \
    --out $W/runs/checks/full_${KIND}_random || FAIL=1
done
echo "checks exit status $FAIL"
[ $FAIL = 0 ] && echo TASK_OK
exit $FAIL
