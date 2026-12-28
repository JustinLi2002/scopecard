#!/bin/bash
#SBATCH --job-name=nb_cards
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH -o /home/anon/nanobeir/logs/cards_%j.log
# Scope cards of NanoBEIR's 13 collections with the published ScopeCard package. Reads the downloaded files. No GPU, no scores.
set -euo pipefail
R=/home/anon/nanobeir
P="$R/venv/bin/python -B"
cd ${NB_CODE:?}
[ ! -e $R/cards ] || { echo "$R/cards is there already"; exit 1; }
rm -rf $R/cards_tmp
$P added/cards/test_nano_cards.py --tool tool_src --jobs 6
$P added/cards/nano_cards.py --tool tool_src --hf $R/snap --out $R/cards_tmp --audit $R/results_audit_v2.tsv --jobs 6
(cd $R/cards_tmp && sha256sum *) > $R/cards.sha256
mv $R/cards_tmp $R/cards
echo CARDS_COMPLETE
