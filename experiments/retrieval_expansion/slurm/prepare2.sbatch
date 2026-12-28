#!/bin/bash
#SBATCH --job-name=nb_prepare2
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH -o /home/anon/nanobeir/logs/prepare2_%j.log
# Document stores and audit with the current rules. Stops if the synthetic tests fail. No model runs.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
($P test_retrieval.py > $R/logs/test_$SLURM_JOB_ID.txt 2>&1 && echo TESTS_OK) || { echo TESTS_FAILED; tail -15 $R/logs/test_$SLURM_JOB_ID.txt; exit 1; }
$P prepare.py --hf $R/snap --out $D --strict
cp $D/audit.tsv $R/results_audit_v2.tsv
sha256sum $D/*.json $D/*.npz $D/audit.tsv $D/*/idrank.npy > $D/files.sha256
du -sh $D
touch $D/COMPLETE
