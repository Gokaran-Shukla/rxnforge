#!/bin/bash
#SBATCH --job-name=rf1_compare
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --mem=100G
#SBATCH --time=336:00:00
#SBATCH --output=%x_%j.out
set -e
source slurm/paths.sh
bash slurm/check_gpu.sh rf
# STEP 1: every rival model on exactly the same reactions
P=$EXT/env_rf/bin/python
[ -f data/features.npz ] || $P scripts/prepare.py $EXT/refdata data
echo "== RxnForge, MACE-OMol, g-xTB"; $P scripts/evaluate.py data rxnforge/weights
echo "== UMA small 1.2.1"; $EXT/env_uma/bin/python scripts/compare.py data uma uma-s-1p2p1 || echo "UMA-S failed (licence accepted and logged in?)"
echo "== UMA medium 1.1"; $EXT/env_uma/bin/python scripts/compare.py data uma uma-m-1p1  || echo "UMA-M failed"
echo "== AIMNet2-rxn";    $EXT/env_aim/bin/python scripts/compare.py data aimnet2rxn     || echo "AIMNet2-rxn failed"
