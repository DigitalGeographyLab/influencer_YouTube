#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:gh200:1
#SBATCH --mem=48G
#SBATCH --partition=gpumedium
#SBATCH --array=0-9
#SBATCH --output=slurm-%A_%a.out

# Label chunks with the local Llama 3.1 8B model.

# Split the configured videos into ten independent array shards.
NUM_CHUNKS=10
VLM_MODEL_KEY=qwen3_vl

# Stop on failures and report each command as it runs.
set -ex

echo "Starting ensemble labeling (llama3_1_8b) chunk $SLURM_ARRAY_TASK_ID/$NUM_CHUNKS at $(date)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"

# Load the shared GPU container configuration.
VLLM_WRAPPER_BASE=/appl/soft/manual/aida/aarch64/vllm/wrappers/0.19.1
export VIRTUAL_ENV=/projappl/project_2006782/leyixu/gpu-env
export _O_SOURCE=/dev/null

# Allow the wrapper’s internal checks to run without stopping the job.
set +e
source "$VLLM_WRAPPER_BASE/common.sh"
set -e

# Resolve the analysis directory from the script location.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "Running 08_ensemble_label_chunks.py --model_key llama3_1_8b --vlm_model_key $VLM_MODEL_KEY --chunk_index $SLURM_ARRAY_TASK_ID --num_chunks $NUM_CHUNKS..."
# Classify this array task’s chunks with Llama 3.1 8B.
singularity --silent exec --nv "$VLLM_WRAPPER_BASE/$CONTAINER_IMAGE" python3 pipeline/08_ensemble_label_chunks.py \
    --model_key llama3_1_8b --vlm_model_key "$VLM_MODEL_KEY" --chunk_index "$SLURM_ARRAY_TASK_ID" --num_chunks "$NUM_CHUNKS"

echo "Ensemble labeling (llama3_1_8b) chunk $SLURM_ARRAY_TASK_ID/$NUM_CHUNKS finished at $(date)"
