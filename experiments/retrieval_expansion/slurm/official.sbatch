#!/bin/bash
#SBATCH --job-name=nb_official
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/nanobeir/logs/official_%j.log
# The evaluator of Sentence Transformers on its own copy of NanoBEIR (31 MB download) against released.py, for two systems.
set -euo pipefail
R=/home/anon/nanobeir
cd ${NB_CODE:?}
export HF_HOME=$R/hf TOKENIZERS_PARALLELISM=true
$R/venv/bin/python -B official.py --hf $R/snap --copy $R/st_copy --released $R/released --out $R/results_official.tsv --systems mpnet bge-base
