#!/bin/bash
#SBATCH --job-name=rxnforge
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=336:00:00
#SBATCH --output=%x_%j.out
# Edit these three paths, then: sbatch slurm/train.sbatch   (submit from the rxnforge folder)
export XTB_EXE=$HOME/xtb-6.7.1/bin/xtb
export MACE_OMOL=$HOME/.cache/mace/MACE-omol-0-extra-large-1024.model
export REFDATA=$PWD/refdata
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
set -e
python -m pytest -q tests
[ -f data/features.npz ] || python scripts/prepare.py "$REFDATA" data
python scripts/train.py data weights_new
