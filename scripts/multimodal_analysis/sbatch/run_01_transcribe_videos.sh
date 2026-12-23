#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=5:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:gh200:1
#SBATCH --mem=32G
#SBATCH --partition=gpumedium

# Transcribe influencer videos with Whisper.

# Stop the job when a command fails.
set -e

echo "Starting transcribe-videos job at $(date)"
echo "Running on host: $(hostname)"
echo "Allocated CPUs: $SLURM_CPUS_ON_NODE"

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

echo "Running 01_transcribe_videos.py..."
# Write timestamped transcript segments to the shared JSONL output.
singularity --silent exec --nv "$VLLM_WRAPPER_BASE/$CONTAINER_IMAGE" python3 pipeline/01_transcribe_videos.py

echo "Finished at $(date)"
