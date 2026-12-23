#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --partition=small

# Label chunks with hosted Llama 3.3 70B inference.


# Stop on failures and report each command as it runs.
set -ex

echo "Starting ensemble labeling (llama3_3_70b) at $(date)"

# Activate the CPU Python environment.
source /projappl/project_2006782/leyixu/cpu-env/bin/activate

# Resolve the analysis directory from the script location.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "Running 08_ensemble_label_chunks.py --model_key llama3_3_70b --vlm_model_key qwen3_vl..."
# Run consolidated hosted inference with Llama 3.3 70B.
python3 pipeline/08_ensemble_label_chunks.py --model_key llama3_3_70b --vlm_model_key qwen3_vl

echo "Ensemble labeling (llama3_3_70b) finished at $(date)"
