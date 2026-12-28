#!/bin/bash
#SBATCH --job-name=nb_final2
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o /home/anon/nanobeir/logs/final2_%j.log
# Takes the place of final.sbatch and builders.sbatch, because the parts of a system ran on two kinds of GPU (added/merge_parts.py).
# No GPU. Tests, merge, check of the parts, the prespecified analysis and the added one, only when all systems and data sets are complete.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
step() { echo "STEP $(date '+%T') $*"; }
step tests
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $P added/test_merge_parts.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $P added/test_builders.py | cut -c1-200
step merge
OMP_NUM_THREADS=1 timeout 5400 $P added/merge_parts.py merge --runs $R/runs --out $R/merged_parts --jobs $SLURM_CPUS_PER_TASK > $R/merge_parts.txt
grep INCOMPLETE $R/merge_parts.txt || true
N=$($P -c "from systems import SYSTEMS, DATASETS; print(len(SYSTEMS) * len(DATASETS))")
M=$(ls $R/merged_parts/*.npz | wc -l); echo "merged $M of $N"
[ "$M" = "$N" ] || { echo "NOT COMPLETE: no analysis"; exit 1; }
step parts
$P added/merge_parts.py report --data $D --runs $R/runs --merged $R/merged_parts --out $R/parts.tsv
step analysis
for x in results builders; do [ ! -e $R/$x ] || mv $R/$x $R/${x}_before_$SLURM_JOB_ID; done
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK $P added/merge_parts.py analyze --data $D --merged $R/merged_parts --released $R/released --pools $R/pools --out $R/results --builders $R/builders
cp $R/runs/selection__*.json $R/parts.tsv $R/results/
(cd $R/results && sha256sum * > ../results.sha256)
step done
echo ANALYSIS_COMPLETE
