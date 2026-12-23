#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=01:00:00
#SBATCH --partition=small
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --array=0-614

# Extract shot keyframes from one video per array task.

# Stop the job when a command fails.
set -e

module purge

# Load Allas and FFmpeg utilities.
module load allas
module load ffmpeg

# Activate the CPU Python environment.
source /projappl/project_2006782/leyixu/cpu-env/bin/activate

# Resolve the analysis directory from the script location.
MMA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO_ROOT=$(cd "$MMA_DIR/../.." && pwd)
cd "$MMA_DIR"

# Select the video corresponding to this array task index.
VIDEO_ID=$(python -c 'import sys; import pandas as pd; from common import config; ids = pd.read_csv(config.VIDEOS_CSV)["video_id"].tolist(); i = int(sys.argv[1]); print(ids[i] if i < len(ids) else "")' "$SLURM_ARRAY_TASK_ID")
if [[ -z "$VIDEO_ID" ]]; then
    echo "No video found for index $SLURM_ARRAY_TASK_ID"
    exit 0
fi

# Configure the source and destination containers.
ALLAS_VIDEO_BUCKET="2006782_youtube_videos"
ALLAS_KEYFRAME_BUCKET="2006782_youtube_videos_keyframes"
# Store temporary downloads in the configured multimodal data directory.
VIDEO_TMP_DIR="${MMA_DATA_DIR:-$REPO_ROOT/data/multimodal}/videos_tmp"
mkdir -p "$VIDEO_TMP_DIR"

VIDEO_PATH="$VIDEO_TMP_DIR/${VIDEO_ID}.mp4"
TAR_FILE="${VIDEO_ID}.tar.gz"

# Skip videos whose keyframe archive already exists.
if rclone lsf "allas:$ALLAS_KEYFRAME_BUCKET/$TAR_FILE" 2>/dev/null | grep -q .; then
    echo "Skipping $VIDEO_ID (keyframe tar already in Allas)"
    exit 0
fi

if [ ! -f "$VIDEO_PATH" ]; then
    # Download the source video when it is not already cached.
    rclone copy "allas:$ALLAS_VIDEO_BUCKET/${VIDEO_ID}.mp4" "$VIDEO_TMP_DIR"
fi

echo "Processing: $VIDEO_ID"
# Detect shots, encode keyframes, and upload the archive to Allas.
python pipeline/02_detect_shots_and_extract_keyframes.py \
    --video_id="$VIDEO_ID" \
    --video_path="$VIDEO_PATH"

# Remove the temporary source video after a successful upload.
rm -f -- "$VIDEO_PATH"
echo "Finished: $VIDEO_ID"
