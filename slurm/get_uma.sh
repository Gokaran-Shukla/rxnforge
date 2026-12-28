#!/bin/bash
# Run once on a login node after setup_env.sh. You type your own Hugging Face read token at the prompt; it stays on this machine.
set -e
export RF_HOME=${RF_HOME:-$PWD}; cd "$RF_HOME/ext"; export HF_HOME=$PWD/hf FAIRCHEM_CACHE_DIR=$PWD/fairchem; umask 077
env_uma/bin/hf auth whoami >/dev/null 2>&1 || env_uma/bin/hf auth login
env_uma/bin/python -c "
from fairchem.core import pretrained_mlip as p
for m in ('uma-s-1p2p1', 'uma-m-1p1'):
    p.get_predict_unit(m, device='cpu'); print(m, 'ready')"
