#!/bin/bash
#SBATCH --job-name=nb_evalgaps
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/nanobeir/logs/evalgaps_%j.log
# Why 8 of 78 as-released scores differ from the evaluator of Sentence Transformers.
set -euo pipefail
R=/home/anon/nanobeir
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$R/venv/bin/python -B checks/evaluator_gaps.py --data $R/data_v2 --copy $R/st_copy --released $R/released --official $R/results_official.tsv --out $R/evaluator_gaps.tsv
