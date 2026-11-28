# Run once in every new HPC terminal:
#     source hpc_env.sh
# Turns on conda + our "sprite" environment and goes to the project folder.
module load conda/miniforge3
eval "$(conda shell.bash hook)"
conda activate sprite
cd ~/Character_Sprite_Generation
echo "Ready: $(python --version), torch $(python -c 'import torch; print(torch.__version__)'), folder $(pwd)"
