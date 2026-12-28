#!/bin/bash
#SBATCH --job-name=nb_pools
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o /home/anon/nanobeir/logs/pools_%j.log
# Shared document lists from the two cheap systems.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
mkdir -p $R/first && ln -sf $R/runs/bm25__*.npz $R/runs/bge-base__*.npz $R/first/
$P collect.py merge --runs $R/first --out $R/first_merged
$P collect.py pools --merged $R/first_merged --out $R/pools
[ $(ls $R/pools/*.npz | wc -l) = 13 ] || { echo "pools incomplete"; exit 1; }
