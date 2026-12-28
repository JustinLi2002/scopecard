#!/bin/bash
#SBATCH --job-name=nb_wait
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=24:00:00
#SBATCH -o /home/anon/nanobeir/logs/wait_%j.log
# Used only when setup runs on the login node: hold the chain until it finishes.
R=/home/anon/nanobeir
until [ -f $R/SETUP_DONE ]; do sleep 60; done
