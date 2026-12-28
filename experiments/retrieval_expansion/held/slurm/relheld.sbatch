#!/bin/bash
#SBATCH --job-name=nb_relheld
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH -o /home/anon/nanobeir/logs/relheld_%j.log
# NanoBEIR as released for e5-mistral, with its end-of-sequence token. The scores without it are set aside.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f $R/held/ok/e5-mistral ] || { echo "HELD e5-mistral: not cleared"; exit 0; }
A=$R/held/set_aside
mkdir -p $A
[ -f $A/e5-mistral_released_without_eos.npz ] || mv $R/released/e5-mistral.npz $A/e5-mistral_released_without_eos.npz
$P held/repair.py released --hf $R/snap --data $D --out $R/released --system e5-mistral
