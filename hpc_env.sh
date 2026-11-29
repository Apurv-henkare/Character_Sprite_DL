# Run once in every new HPC terminal (safe to run again any time):
#     source ~/Character_Sprite_Generation/hpc_env.sh
# Turns on conda + our "sprite" environment and goes to the project folder.
module load conda/miniforge3
eval "$(conda shell.bash hook)"
# Leave any environment that is already active, otherwise "conda activate sprite" does nothing
# while "module load" has put the base Python first on PATH.
while [ -n "$CONDA_PREFIX" ]; do conda deactivate || break; done
conda activate sprite
hash -r
cd ~/Character_Sprite_Generation
echo "Ready: $(python --version), torch $(python -c 'import torch; print(torch.__version__)'), folder $(pwd)"
