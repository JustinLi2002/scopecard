#!/bin/bash
#SBATCH --job-name=gm_gatecheck
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH -o /home/anon/benchscope4/gowalla_more/logs/gatecheck_%j.log
# If a model misses its published value by more than 0.003, or the target runs would take too long, this job fails,
# sends a mail, and nothing after it starts.
set -euo pipefail
R=/home/anon/benchscope4
W=$R/gowalla_more
T=$R/gowalla/target
PY="$R/env/bin/python -I -B"
C=${GM_CODE:?}/gowalla_expansion
cd /tmp
$PY $C/gatecheck.py --runs $W/runs --timing $W/timing
