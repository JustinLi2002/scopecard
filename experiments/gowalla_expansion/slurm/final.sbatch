#!/bin/bash
#SBATCH --job-name=gm_final
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o /home/anon/benchscope4/gowalla_more/logs/final_%j.log
# The analysis of all six models, which writes nothing unless every run is complete and consistent, and the files for the
# next connection: small.tgz (analysis, records of the runs, logs) and counts.tar (the scorer's counts and lists).
# The log holds no result.
set -uo pipefail
R=/home/anon/benchscope4
W=$R/gowalla_more
T=$R/gowalla/target
PY="$R/env/bin/python -I -B"
C=${GM_CODE:?}/gowalla_expansion
O=$R/gowalla
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd $W
FAIL=0
echo "finished runs: $(ls runs/E1/*/DONE runs/E2/*/DONE 2>/dev/null | wc -l) of $(grep -c . $C/slurm/tasks.tsv)"
$PY $C/analyze_more.py --new $W/runs --old $O/runs --counts $O/posthoc/counts --target $T --main $O/analysis --posthoc $O/posthoc/analysis --out $W/analysis || FAIL=1
mkdir -p fetch
find analysis timing logs runs -type f \( -name '*.json' -o -name '*.tsv' -o -name '*.md' -o -name '*.log' \) ! -name "final_*" 2>/dev/null | LC_ALL=C sort > fetch/small.txt
tar czf fetch/small.tgz -T fetch/small.txt || FAIL=1
find runs -type f -name '*.npz' | LC_ALL=C sort > fetch/counts.txt
tar cf fetch/counts.tar -T fetch/counts.txt || FAIL=1
(cd fetch && sha256sum small.tgz counts.tar > files.sha256 && cat files.sha256 && du -m small.tgz counts.tar)
[ $FAIL = 0 ] && echo ANALYSIS_COMPLETE
exit $FAIL
