#!/bin/bash
#SBATCH --job-name=nb_prepare
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH -o /home/anon/nanobeir/logs/prepare_%j.log
set -euo pipefail
R=/home/anon/nanobeir
cd ${NB_CODE:?}
($R/venv/bin/python -B test_retrieval.py > $R/logs/test_$SLURM_JOB_ID.txt 2>&1 && echo TESTS_OK) || { echo TESTS_FAILED; tail -5 $R/logs/test_$SLURM_JOB_ID.txt; }
$R/venv/bin/python -B prepare.py --hf $R/snap --out $R/data
sha256sum $R/data/*.json $R/data/*.npz $R/data/audit.tsv $R/data/*/idrank.npy > $R/data/files.sha256
du -sh $R/data
