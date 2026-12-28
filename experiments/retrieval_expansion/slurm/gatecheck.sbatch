#!/bin/bash
#SBATCH --job-name=nb_gatecheck
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /home/anon/nanobeir/logs/gatecheck_%j.log
# Compare with the published MTEB values. Systems more than one point away are held, not run.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
$P collect.py merge --runs $R/gate_runs --out $R/gate_merged
$P collect.py gate --data $D --merged $R/gate_merged --published published_mteb.json --ok $R/gate_ok | tee $R/gate.txt
[ -f $R/gate_ok/bge-base ] || { echo "bge-base was not cleared: the pools would rest on it"; exit 1; }
