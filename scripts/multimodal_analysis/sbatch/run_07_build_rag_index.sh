#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=small

# Build retrieval indexes for the activity and experience taxonomies.

# Stop the job when a command fails.
set -e

echo "Starting taxonomy RAG index build job at $(date)"

# Load Roihu’s Python data environment.
module load python-data
# Activate the CPU Python environment.
source /projappl/project_2006782/leyixu/cpu-env/bin/activate

# Resolve the analysis directory from the script location.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "Running 07_build_taxonomy_rag_index.py..."
# Save retrieval indexes for activities and experiences.
python pipeline/07_build_taxonomy_rag_index.py

echo "RAG index build job finished at $(date)"
