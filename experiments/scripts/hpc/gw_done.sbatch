#!/bin/bash
#SBATCH --job-name=gw_done
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH -o /home/anon/benchscope4/gowalla/logs/done_%j.log
# Gowalla measured-c, the last job of connection 3 (gw_conn3.sh), after every E1 and E2 array:
# the prespecified analysis of tier 1, then a tarball for the next connection with every run's
# records (no checkpoints), the logs and the analysis. Its mail is the sign that everything is
# over: COMPLETED means that all 32 runs are complete and consistent, because analyze_gowalla.py
# writes nothing otherwise; FAILED means that something is missing, and this log says what.
# This log holds no result. Nothing is fetched before the WN18RR cut is drafted (Section 13).
set -uo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd $W
FAIL=0
N=$(ls runs/E1/*/DONE runs/E2/*/DONE 2>/dev/null | wc -l)
echo "finished runs: $N of $(wc -l < scripts/hpc/gw_tasks.txt)"
$PY -I scripts/analyze_gowalla.py runs target analysis --tier 1 && $PY -I scripts/summarize_gowalla.py analysis || FAIL=1
mkdir -p fetch
find runs/E1 runs/E2 analysis logs -type f ! -name '*.pt' ! -name '*.tmp' ! -name 'done_*.log' | LC_ALL=C sort > fetch/files.txt
tar czf fetch/gw_runs.tgz -T fetch/files.txt || FAIL=1
sha256sum fetch/gw_runs.tgz | tee fetch/gw_runs.sha256
echo "$(wc -l < fetch/files.txt) files, $(wc -c < fetch/gw_runs.tgz) bytes; runs on disk: $(du -sh runs | cut -f1)"
[ $FAIL = 0 ] && echo TASK_OK
exit $FAIL
