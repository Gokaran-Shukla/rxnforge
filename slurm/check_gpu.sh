#!/bin/bash
# Does every environment see the GPU?   srun --gpus=1 --constraint=a100 --time=00:10:00 --mem=16G bash slurm/check_gpu.sh
export RF_HOME=${RF_HOME:-$PWD}; bad=0
nvidia-smi | sed -n 3p
for e in ${1:-rf uma aim}; do
  [ -x "$RF_HOME/ext/env_$e/bin/python" ] || { echo "env_$e: not installed"; continue; }
  "$RF_HOME/ext/env_$e/bin/python" -c "
import sys, torch
ok = torch.cuda.is_available() and float((torch.ones(8, device='cuda') * 2).sum()) == 16
print('env_$e: torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU works' if ok else 'GPU NOT USABLE'); sys.exit(not ok)" || bad=1
done
[ $bad = 0 ] || echo "PyTorch and the GPU driver do not match: send this output before submitting jobs"
exit $bad
