"""Configuration for the multimodal analysis pipeline."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    ANALYSIS_DATA_DIR,
    CACHE_DIR,
    COMMENT_SENTIMENT_PKL,
    INFLUENCER_CHANNELS_CSV,
    INFLUENCER_COMMENTS_CSV,
    INFLUENCER_VIDEOS_CSV,
    MANUAL_ANNOTATION_DIR,
    MULTIMODAL_DATA_DIR,
    NATIONAL_PARKS_CSV,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)

# Import repository-wide paths and define the multimodal artifact locations.
DATA_DIR = MULTIMODAL_DATA_DIR
VIDEOS_CSV = INFLUENCER_VIDEOS_CSV

CAPTIONS_DIR = DATA_DIR / "frame_captions"
TRANSCRIPTS_JSONL = DATA_DIR / "transcripts_whisper.jsonl"
RAG_INDEX_DIR = DATA_DIR / "rag_index"
CHUNK_LABELS_DIR = DATA_DIR / "chunk_labels"
VIDEO_LABELS_DIR = DATA_DIR / "video_labels"

# Taxonomy CSVs and their column mappings.
TAXONOMY_ACTIVITIES_PATH = DATA_DIR / "taxonomy" / "nbt_activities.csv"
TAXONOMY_EXPERIENCES_PATH = DATA_DIR / "taxonomy" / "nbt_experiences.csv"

TAXONOMIES = {
    "activities": {
        "path": TAXONOMY_ACTIVITIES_PATH,
        "label_col": "activity_category",
        "group_col": "activity_category",
        "definition_col": None,
        "example_col": None,
    },
    "experiences": {
        "path": TAXONOMY_EXPERIENCES_PATH,
        "label_col": "experience",
        "group_col": "NCP",
        "definition_col": "definition",
        "example_col": None,
        "include_when_col": "include_when",
        "exclude_when_col": "exclude_when",
        "distinguish_col": "distinguish_from",
    },
}

# Allas containers for source videos and keyframe archives.
ALLAS_VIDEO_CONTAINER = "2006782_youtube_videos"
ALLAS_KEYFRAME_CONTAINER = "2006782_youtube_videos_keyframes"

# Shot detection and keyframe sampling.
SHOT_DETECTOR_ADAPTIVE_THRESHOLD = 3.0
MIN_SHOT_LEN_SECONDS = 1.0
MAX_KEYFRAMES_PER_VIDEO = 120
TARGET_KEYFRAME_INTERVAL_SECONDS = 15.0

# CLIP image deduplication.
CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"
CLIP_DEDUP_SIMILARITY_THRESHOLD = 0.9

# Vision-language captioning models and prompts.
CAPTION_VLM_MODELS = [
    {"key": "llava_next", "hf_name": "llava-hf/llava-v1.6-mistral-7b-hf", "family": "llava_next"},
    {"key": "qwen3_vl",   "hf_name": "Qwen/Qwen3-VL-8B-Instruct",         "family": "qwen3_vl"},
]
CAPTION_MAX_NEW_TOKENS = 160
CAPTION_SYSTEM_PROMPT = """
You are a neutral visual observer. You will be shown several frames, in
chronological order, from a single continuous shot of a video. Describe
ONLY what is literally visible across the frames:
- Setting/environment: terrain, landscape, indoor/outdoor, weather, time of day
- People: precise physical posture and action (e.g. "crouching to inspect a
  plant", "paddling", "walking with trekking poles"), not generic phrasing
  like "a person outside"
- Equipment/gear/objects: name them specifically (e.g. "skis", "kayak",
  "tent", "climbing rope", "camera on a tripod") rather than generically
- Any visible motion or change from the first frame to the last
Do not interpret intent, mood, activity names, or experience types.
Do not speculate about anything outside the frame.
Respond with 1-3 factual, specific sentences describing the shot as a whole,
no more than 60 words.
""".strip()
CAPTION_USER_PROMPT = "Describe this shot."

# Whisper transcription and audio-event thresholds.
WHISPER_MODEL_NAME = "medium"

WHISPER_NO_SPEECH_PROB_THRESHOLD = 0.6
WHISPER_AVG_LOGPROB_THRESHOLD = -1.0
WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.4

AUDIO_EVENT_FRAME_SECONDS = 1.0
AUDIO_EVENT_SILENCE_RMS_THRESHOLD = 0.01

# Transcript-caption alignment and chunk fusion.
CHUNK_WINDOW_SECONDS = 20.0
CAPTION_DEDUP_WITHIN_CHUNK_THRESHOLD = 0.95

# Named-entity and structured-PII redaction.
PRIVACY_NER_MODEL_NAME = "Babelscape/wikineural-multilingual-ner"
PRIVACY_NER_ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
PRIVACY_NER_SCORE_THRESHOLD = 0.8
PRIVACY_NER_WINDOW_MAX_CHARS = 800
PRIVACY_NER_BATCH_SIZE = 64

PRIVACY_REGEX_MIN_PHONE_DIGITS = 6
PRIVACY_REGEX_MIN_DIGIT_RUN = 4

# Taxonomy retrieval.
RAG_EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RAG_TOP_K = 6

# Six local or hosted LLMs used for chunk classification.
ENSEMBLE_MODELS = [
    {"key": "poro2_8b",     "hf_name": "LumiOpen/Llama-Poro-2-8B-Instruct",     "family": "lumiopen", "size": "small", "backend": "vllm_local"},
    {"key": "poro2_70b",    "hf_name": "LumiOpen/Llama-Poro-2-70B-Instruct",    "family": "lumiopen", "size": "big",   "backend": "aitta"},
    {"key": "qwen3_8b",     "hf_name": "Qwen/Qwen3-8B",                         "family": "qwen",     "size": "small", "backend": "vllm_local"},
    {"key": "qwen36_27b",   "hf_name": "Qwen/Qwen3.6-27B",                      "family": "qwen",     "size": "big",   "backend": "aitta"},
    {"key": "llama3_1_8b",  "hf_name": "meta-llama/Llama-3.1-8B-Instruct",      "family": "meta",     "size": "small", "backend": "vllm_local"},
    {"key": "llama3_3_70b", "hf_name": "meta-llama/Llama-3.3-70B-Instruct",     "family": "meta",     "size": "big",   "backend": "aitta"},
]
ENSEMBLE_MAX_NEW_TOKENS = 512

CHUNK_TEXT_MAX_CHARS = 4000

VIDEO_DESCRIPTION_MAX_CHARS = 400

# Hosted inference endpoints, retries, and concurrency.
AITTA_BASE_URL = "https://aitta-api.csc.fi/openai/v1"
AITTA_RATE_LIMIT_BACKOFF_SECONDS = 60
AITTA_MAX_RETRIES = 5
AITTA_MAX_CONCURRENT_REQUESTS = 8

# Model coverage and video-level vote settings.
ENSEMBLE_MODEL_MIN_COVERAGE = 0.5
ENSEMBLE_VOTE_MIN_SELECTED = 4
