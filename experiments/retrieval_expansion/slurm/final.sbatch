#!/bin/bash
#SBATCH --job-name=nb_final
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH -o /home/anon/nanobeir/logs/final_%j.log
# Merge every run and apply the prespecified analysis, only when all systems and data sets are complete.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
$P collect.py merge --runs $R/runs --out $R/merged | tee $R/merge.txt
N=$($P -c "from systems import SYSTEMS, DATASETS; print(len(SYSTEMS) * len(DATASETS))")
M=$(ls $R/merged/*.npz | wc -l); echo "merged $M of $N"
[ "$M" = "$N" ] || { echo "NOT COMPLETE: no analysis"; exit 1; }
$P analyze.py --data $D --merged $R/merged --released $R/released --pools $R/pools --out $R/results
cp $R/runs/selection__*.json $R/results/
(cd $R/results && sha256sum * > ../results.sha256)
echo ANALYSIS_COMPLETE
