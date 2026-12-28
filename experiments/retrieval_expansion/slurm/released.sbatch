#!/bin/bash
#SBATCH --job-name=nb_released
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/nanobeir/logs/released_%A_%a.log
# NanoBEIR as released, for all 16 systems.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SYS=($($P -c "from systems import SYSTEMS; print(*SYSTEMS)"))
$P released.py --hf $R/snap --data $D --out $R/released --system ${SYS[$SLURM_ARRAY_TASK_ID]}
