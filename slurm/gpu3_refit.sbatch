#!/bin/bash
#SBATCH --job-name=rf3_refit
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
# STEP 3: recompute features with the fine-tuned model, refit the coupled-cluster head, score everything
P=$EXT/env_rf/bin/python
export RXNFORGE_FINETUNED=$PWD/runs/ft1/finetuned.pt
$P scripts/prepare.py $EXT/refdata data_ft1
$P scripts/train.py data_ft1 weights_ft1
$P scripts/evaluate.py data_ft1 weights_ft1
echo "To use it: export RXNFORGE_FINETUNED=$RXNFORGE_FINETUNED and RxnForge(..., weights='weights_ft1')"
