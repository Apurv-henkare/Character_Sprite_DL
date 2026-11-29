#!/bin/bash
# Generic CPU-only job: runs a Python module with a chosen conda environment.
# No GPU is requested, so it does not wait for a GPU slice.
#
# Usage (from ~/Character_Sprite_Generation, on the HPC):
#     mkdir -p outputs/logs
#     sbatch jobs/cpu_job.sh <env> <module> [arguments...]
# Example:
#     sbatch jobs/cpu_job.sh tfcalib src.calibrate_paper --model ~/mdigan-characters-model
#
#SBATCH --job-name=sprite-cpu
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/%x-%j.out

set -e
cd "$SLURM_SUBMIT_DIR"
ENV_NAME="$1"; shift
PY="$HOME/.conda/envs/$ENV_NAME/bin/python"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTEROP_THREADS=2

echo "job $SLURM_JOB_ID  node $(hostname)  started $(date)  cpus $SLURM_CPUS_PER_TASK"
echo "python: $PY  ($("$PY" --version 2>&1))"
echo "command: python -m $*"
echo "------------------------------------------------------------"
"$PY" -u -m "$@"
echo "------------------------------------------------------------"
echo "finished $(date)"
