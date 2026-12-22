#!/bin/bash
#SBATCH --job-name=gw_lsum
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH -o /home/anon/benchscope4/gowalla/logs/lsum_%j.log
# Gowalla, post hoc analysis: after the 16 count tasks and the toy tests (gw_conn5.sh). It writes
# posthoc/analysis only if every check passes; its mail says that everything is over.
set -euo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd $W
$PY -I scripts/analyze_gowalla_local.py posthoc/counts target analysis posthoc/analysis
find posthoc/analysis posthoc/counts -type f | LC_ALL=C sort | xargs sha256sum > posthoc/files.tmp
mv posthoc/files.tmp posthoc/files.sha256
echo "$(wc -l < posthoc/files.sha256) files, $(du -sh posthoc | cut -f1)"
echo TASK_OK
