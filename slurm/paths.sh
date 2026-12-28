export RF_HOME=${RF_HOME:-$SLURM_SUBMIT_DIR}
export EXT=$RF_HOME/ext XTB_EXE=$RF_HOME/ext/xtb-6.7.1/bin/xtb MACE_OMOL=$RF_HOME/ext/MACE-omol-0.model
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd "$RF_HOME"
