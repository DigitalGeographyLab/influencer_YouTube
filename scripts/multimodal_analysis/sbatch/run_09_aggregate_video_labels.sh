#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=small

# Aggregate chunk labels into video-level ensemble votes.


# Stop the job when a command fails.
set -e

echo "Starting video-level ensemble vote job at $(date)"

# Load Roihu’s Python data environment.
module load python-data
# Activate the CPU Python environment.
source /projappl/project_2006782/leyixu/cpu-env/bin/activate

# Resolve the analysis directory from the script location.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Select the fused-chunk source; the default is Qwen3-VL.
VLM_MODEL_KEY="${1:-qwen3_vl}"
echo "Running 09_aggregate_video_labels.py --vlm_model_key $VLM_MODEL_KEY..."
# Write activity and experience labels for every vote threshold.
python pipeline/09_aggregate_video_labels.py --vlm_model_key "$VLM_MODEL_KEY"

echo "Ensemble vote job finished at $(date)"
