#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:1
#SBATCH --mem=16G
#SBATCH --partition=gpumedium

# Deduplicate keyframes with CLIP on one GPU.

# Stop the job when a command fails.
set -e

echo "Starting CLIP keyframe dedup job at $(date)"

# Load the shared GPU container configuration.
VLLM_WRAPPER_BASE=/appl/soft/manual/aida/aarch64/vllm/wrappers/0.19.1
export VIRTUAL_ENV=/projappl/project_2006782/leyixu/gpu-env
export _O_SOURCE=/dev/null  # silences a harmless `dirname: missing operand` from common.sh
# Allow the wrapper’s internal checks to run without stopping the job.
set +e
source "$VLLM_WRAPPER_BASE/common.sh"
set -e

# Resolve the analysis directory from the script location.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "Running 03_clip_dedup.py..."
# Prune duplicate frames and replace the Allas archive.
singularity --silent exec --nv "$VLLM_WRAPPER_BASE/$CONTAINER_IMAGE" python3 pipeline/03_clip_dedup.py

echo "CLIP dedup job finished at $(date)"
