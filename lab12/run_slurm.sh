#!/bin/bash
#SBATCH --partition=test
#SBATCH --time=0:15:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1

export OMP_NUM_THREADS=4
srun python cg_hybrid.py
