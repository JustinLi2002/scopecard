#!/bin/bash
#SBATCH --job-name=nb_some_held
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH -o /home/anon/nanobeir/logs/some_held_%j.log
# Fails, and so sends a mail, when the gate held a system. The others go on.
grep -E 'HELD|CHECK' /home/anon/nanobeir/gate.txt && exit 1
echo "every system was cleared"
