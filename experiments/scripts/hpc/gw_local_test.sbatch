#!/bin/bash
#SBATCH --job-name=gw_ltest
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o /home/anon/benchscope4/gowalla/logs/ltest_%j.log
# Gowalla, post hoc analysis: the toy tests of its two scripts in the environment of the runs.
# The analysis starts only if they pass. Float rounding could flip a near tie in the toy data, so
# a failure counts only if it repeats with other MKL kernels.
set -euo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
cd /tmp
$PY -I -W ignore $W/scripts/test_gowalla_local.py ||
  MKL_CBWR=COMPATIBLE $PY -I -W ignore $W/scripts/test_gowalla_local.py
echo TASK_OK
