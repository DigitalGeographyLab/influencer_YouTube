#!/bin/bash

#SBATCH --account=project_2006782
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:gh200:1
#SBATCH --mem=32G
#SBATCH --partition=gpumedium

# Transcribe selected videos to JSON and scrub personal information.


# Allow an optional Whisper language override before the video IDs.
FORCE_LANGUAGE=""
if [ "${1:-}" = "--language" ]; then
  FORCE_LANGUAGE="$2"
  shift 2
fi
VIDEO_IDS="$@"

set -e

echo "Starting transcribe-to-json job at $(date)"
echo "Video IDs: $VIDEO_IDS"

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

# Preserve the transcription status while still scrubbing partial outputs.
TRANSCRIBE_RC=0
# Transcribe only the requested video IDs, with an optional language override.
if [ -n "$FORCE_LANGUAGE" ]; then
  echo "Forcing Whisper language: $FORCE_LANGUAGE"
  singularity --silent exec --nv "$VLLM_WRAPPER_BASE/$CONTAINER_IMAGE" python3 \
      tools/transcribe_videos_to_json.py --language "$FORCE_LANGUAGE" --video_ids $VIDEO_IDS || TRANSCRIBE_RC=$?
else
  singularity --silent exec --nv "$VLLM_WRAPPER_BASE/$CONTAINER_IMAGE" python3 \
      tools/transcribe_videos_to_json.py --video_ids $VIDEO_IDS || TRANSCRIBE_RC=$?
fi

# Scrub all successfully generated transcript files.
singularity --silent exec --nv "$VLLM_WRAPPER_BASE/$CONTAINER_IMAGE" python3 \
    tools/ner_scrub_transcript_jsons.py --video_ids $VIDEO_IDS

echo "Finished at $(date) (transcribe rc=$TRANSCRIBE_RC)"
# Return the transcription status even if some videos failed.
exit $TRANSCRIBE_RC
