#!/bin/bash
# Generic GPU job: runs one Python module of this project on a GPU node.
#
# Usage (from ~/Character_Sprite_Generation, on the HPC):
#     mkdir -p outputs/logs
#     sbatch jobs/gpu_job.sh <module> [arguments...]
# Examples:
#     sbatch --time=00:30:00 jobs/gpu_job.sh src.checks.check_metrics
#     sbatch --time=04:00:00 --job-name=replica jobs/gpu_job.sh src.train --run replica
#
# Check:   squeue -u $USER
# Output:  outputs/logs/<job-name>-<job-id>.out     (see it live: tail -f outputs/logs/...)
# Cancel:  scancel <job-id>
#
#SBATCH --job-name=sprite
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1                 # any free GPU slice in rtx (48 GB or 24 GB)
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00              # override with: sbatch --time=HH:MM:SS ...
#SBATCH --output=outputs/logs/%x-%j.out

set -e
module load conda/miniforge3
eval "$(conda shell.bash hook)"
conda activate sprite
cd "$SLURM_SUBMIT_DIR"

echo "job $SLURM_JOB_ID  node $(hostname)  started $(date)"
nvidia-smi -L
echo "command: python -m $*"
echo "------------------------------------------------------------"
python -u -m "$@"
echo "------------------------------------------------------------"
echo "finished $(date)"
