#!/bin/bash
#SBATCH --job-name=estsim
#SBATCH --partition=defq
#SBATCH --qos=4gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=200
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00
#SBATCH --output=estsim_%j.out
#SBATCH --error=estsim_%j.err
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
echo "node $(hostname) | cpus $SLURM_CPUS_PER_TASK | start $(date -Is)"
"$HOME"/.conda/envs/m2/bin/python -c "import os; print('visible cores:', len(os.sched_getaffinity(0)))"
"$HOME"/.conda/envs/m2/bin/python estimator_simulation.py --reps 5000 --inner 1000 --ntest 20000 --out estsim
echo "end $(date -Is)"
