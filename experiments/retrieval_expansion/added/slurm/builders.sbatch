#!/bin/bash
#SBATCH --job-name=nb_builders
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH -o /home/anon/nanobeir/logs/builders_%j.log
# Added analysis of Section 11, entry 3: do the two systems behind NanoBEIR's documents lose less? No GPU.
set -euo pipefail
R=/home/anon/nanobeir
cd ${NB_CODE:?}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
$R/venv/bin/python -B added/test_builders.py > /dev/null
$R/venv/bin/python -B added/builders.py --data $R/data_v2 --merged $R/merged --released $R/released --results $R/results --out $R/builders
echo BUILDERS_COMPLETE
