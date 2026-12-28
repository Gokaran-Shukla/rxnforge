#!/bin/bash
# Run once on a login node with internet: bash slurm/setup_env.sh   (installs under $RF_HOME, default: this folder)
set -e
export RF_HOME=${RF_HOME:-$PWD}; mkdir -p "$RF_HOME/ext"; cd "$RF_HOME/ext"
python3 -m venv env_rf  && env_rf/bin/pip install -q -U pip && env_rf/bin/pip install -e "$RF_HOME[train]"
python3 -m venv env_uma && env_uma/bin/pip install -q -U pip && env_uma/bin/pip install "fairchem-core>=2.16" ase        # separate: needs another e3nn than MACE
python3 -m venv env_aim && env_aim/bin/pip install -q -U pip && env_aim/bin/pip install aimnet ase
[ -d refdata ] || git clone --depth 1 https://github.com/aoterodelaroza/refdata
[ -d g-xtb ]   || git clone --depth 1 https://github.com/grimme-lab/g-xtb
[ -d xtb-6.7.1 ] || tar -xf g-xtb/binaries/xtb-*-linux-x86_64.tar.xz
[ -f MACE-omol-0.model ] || curl -L -o MACE-omol-0.model https://github.com/ACEsuit/mace-foundations/releases/download/mace_omol_0/MACE-omol-0-extra-large-1024.model
echo "Transition1x: download Transition1x.h5 from https://doi.org/10.6084/m9.figshare.19614657.v4 into $PWD"
echo "UMA: accept the terms at https://huggingface.co/facebook/UMA, then run: env_uma/bin/hf auth login"
