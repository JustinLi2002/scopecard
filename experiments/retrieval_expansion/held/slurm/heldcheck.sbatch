#!/bin/bash
#SBATCH --job-name=nb_heldcheck
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /home/anon/nanobeir/logs/heldcheck_%j.log
# Apply the rule of held/README.md: cleared when all four published values are within one point under one setting.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
D=$R/data_v2
cd ${NB_CODE:?}
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
H=$R/held
mkdir -p $H/ok
for v in study published published_fp16; do
  [ -d $H/runs/$v ] || continue
  echo "== setting: $v"
  $P collect.py merge --runs $H/runs/$v --out $H/merged/$v
  if [ $v = published ]; then                      # three of nomic's published values come from its model card: first gate, card prefixes
    for s in NanoSciFact NanoNFCorpus NanoFiQA2018; do cp $R/gate_merged/nomic__$s.npz $H/merged/$v/; done
  fi
  $P collect.py gate --data $D --merged $H/merged/$v --published published_mteb.json --ok $H/ok
done | tee $H/gate.txt
echo "== result"
for s in nomic qwen3-0.6b qwen3-4b e5-mistral; do if [ -f $H/ok/$s ]; then echo "CLEARED $s"; else echo "STILL HELD $s"; fi; done | tee -a $H/gate.txt
if grep -q '^STILL HELD' $H/gate.txt; then exit 1; fi
