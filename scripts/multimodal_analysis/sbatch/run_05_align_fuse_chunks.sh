#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:gh200:1
#SBATCH --mem=16G
#SBATCH --partition=gpumedium

# Align transcripts and captions into fused multimodal chunks.

# Stop the job when a command fails.
set -e

echo "Starting CLIP alignment + chunk fusion job at $(date)"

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

MODEL_KEY="${1:?Usage: sbatch run_05_align_fuse_chunks.sh <llava_next|qwen3_vl>}"

echo "Running 05_align_fuse_chunks.py --model_key $MODEL_KEY..."
# Fuse the selected VLM captions with Whisper transcripts.
singularity --silent exec --nv "$VLLM_WRAPPER_BASE/$CONTAINER_IMAGE" python3 pipeline/05_align_fuse_chunks.py --model_key "$MODEL_KEY"

echo "Alignment + fusion job finished at $(date)"
