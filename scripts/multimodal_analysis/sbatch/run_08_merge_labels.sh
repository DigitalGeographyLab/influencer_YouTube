#!/bin/bash


#SBATCH --account=project_2006782
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=small

# Merge chunk-label shards for the selected model.

# Require the model key when submitting the merge job.
MODEL_KEY="${1:?Usage: sbatch run_08_merge_labels.sh <model_key>}"

# Stop on failures and report each command as it runs.
set -ex

echo "Starting ensemble-label shard merge (model_key=$MODEL_KEY) at $(date)"

# Activate the CPU Python environment.
source /projappl/project_2006782/leyixu/cpu-env/bin/activate

# Resolve the analysis directory from the script location.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Consolidate label shards for the selected model.
python3 pipeline/08_ensemble_label_chunks.py --model_key "$MODEL_KEY" --merge_only

echo "Merge finished at $(date)"
