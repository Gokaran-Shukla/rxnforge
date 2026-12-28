#!/bin/bash
#SBATCH --job-name=rf2_finetune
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
# STEP 2: fine-tune the foundation model. Resubmit the same script to resume after a time-out.
# Out of memory: add  --train last  or lower --nt1x / --k / --maxatoms
P=$EXT/env_rf/bin/python
[ -f data/features.npz ] || $P scripts/prepare.py $EXT/refdata data
$P scripts/finetune.py --data data --t1x $EXT/Transition1x.h5 --out runs/ft1
