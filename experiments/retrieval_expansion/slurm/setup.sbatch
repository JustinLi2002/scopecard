#!/bin/bash
#SBATCH --job-name=nb_setup
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH -o /home/anon/nanobeir/logs/setup_%j.log
# Run a private copy, so that nothing can change the script while it runs.
T=$(mktemp -d)
cp ${NB_CODE:?}/slurm/setup.sh $T/setup.sh
bash $T/setup.sh
