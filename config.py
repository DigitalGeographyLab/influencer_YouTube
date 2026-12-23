"""Shared repository paths."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

PREPROCESSING_DATA_DIR = DATA_DIR / "preprocessing"
RAW_DATA_DIR = PREPROCESSING_DATA_DIR / "raw"
PROCESSED_DATA_DIR = PREPROCESSING_DATA_DIR / "processed"
MULTIMODAL_DATA_DIR = Path(os.environ.get("MMA_DATA_DIR", DATA_DIR / "multimodal"))
ANALYSIS_DATA_DIR = DATA_DIR / "analysis"
CACHE_DIR = Path(os.environ.get(
    "MMA_CACHE_DIR",
    PROJECT_ROOT.parent / "transformers_cache",
))

NATIONAL_PARKS_CSV = RAW_DATA_DIR / "national_parks.csv"
GEOTAG_VIDEOS_CSV = RAW_DATA_DIR / "youtube_videos_geotag.csv"
KEYWORD_VIDEOS_CSV = RAW_DATA_DIR / "youtube_videos_keyword.csv"
GEOTAG_CHANNELS_CSV = RAW_DATA_DIR / "youtube_channels_geotag.csv"
KEYWORD_CHANNELS_CSV = RAW_DATA_DIR / "youtube_channels_keyword.csv"
NBT_KEYWORDS_CSV = RAW_DATA_DIR / "nbt_keywords.csv"

CLEANED_VIDEOS_CSV = PROCESSED_DATA_DIR / "youtube_videos.csv"
CLEANED_CHANNELS_CSV = PROCESSED_DATA_DIR / "youtube_channels.csv"
INFLUENCER_VIDEOS_CSV = PROCESSED_DATA_DIR / "youtube_influencer_videos.csv"
INFLUENCER_CHANNELS_CSV = PROCESSED_DATA_DIR / "youtube_influencer_channels.csv"

INFLUENCER_COMMENTS_CSV = ANALYSIS_DATA_DIR / "youtube_influencer_comments.csv"
COMMENT_SENTIMENT_PKL = ANALYSIS_DATA_DIR / "youtube_influencer_comment_sentiment_scored.pkl"
MANUAL_ANNOTATION_DIR = ANALYSIS_DATA_DIR / "manual_annotation"
