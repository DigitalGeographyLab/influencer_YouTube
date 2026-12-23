#!/bin/bash


#SBATCH --account=project_2006782
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:gh200:1
#SBATCH --mem=8G
#SBATCH --partition=gpumedium

# Merge caption shards for the selected vision-language model.

# Require the model key when submitting the merge job.
MODEL_KEY="${1:?Usage: sbatch run_04_merge_captions.sh <llava_next|qwen3_vl>}"

# Stop on failures and report each command as it runs.
set -ex

echo "Starting caption shard merge (model_key=$MODEL_KEY) at $(date)"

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

# Consolidate caption shards for the selected VLM.
singularity --silent exec "$VLLM_WRAPPER_BASE/$CONTAINER_IMAGE" python3 pipeline/04_frame_captioning.py \
    --model_key "$MODEL_KEY" --merge_only

echo "Merge finished at $(date)"
