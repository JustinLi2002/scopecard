#!/bin/bash
#SBATCH --job-name=gw_build
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o /home/anon/benchscope4/gowalla/logs/build_%j.log
# Gowalla measured-c (MEASURED_C_GOWALLA_DESIGN.md Section 2): rebuild the declared target on
# HPC and run acceptance checks 1-8; check 8 compares target_files.sha256 with the laptop
# build's copy (reference/), i.e. the byte-identical rebuild required before any training here.
set -euo pipefail
W=/home/anon/benchscope4/gowalla
PY=/home/anon/benchscope4/env/bin/python
$PY -c "import sys, numpy; print('python', sys.version.split()[0], 'numpy', numpy.__version__)"
cd /tmp
$PY -I $W/scripts/build_gowalla_target.py $W/data/loc-gowalla_totalCheckins.txt.gz $W/data/release $W/target
$PY -I $W/scripts/accept_gowalla_target.py $W/data/loc-gowalla_totalCheckins.txt.gz $W/data/release $W/target \
  --reference $W/reference/target_files.sha256
echo TASK_OK
