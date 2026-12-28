#!/bin/bash
# After setup_env.sh: bash slurm/submit_all.sh     (step 1, then 2, then 3)
a=$(sbatch --parsable slurm/gpu1_compare.sbatch); b=$(sbatch --parsable --dependency=afterany:$a slurm/gpu2_finetune.sbatch)
c=$(sbatch --parsable --dependency=afterok:$b slurm/gpu3_refit.sbatch); echo "submitted: compare $a, fine-tune $b, refit $c"
