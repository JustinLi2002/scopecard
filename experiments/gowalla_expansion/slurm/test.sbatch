#!/bin/bash
#SBATCH --job-name=gm_test
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /home/anon/benchscope4/gowalla_more/logs/test_%j.log
# All tests on toy data, on the processor.
set -euo pipefail
R=/home/anon/benchscope4
W=$R/gowalla_more
T=$R/gowalla/target
PY="$R/env/bin/python -I -B"
C=${GM_CODE:?}/gowalla_expansion
cd /tmp
$PY $C/test_more.py --threads 8
echo TASK_OK
