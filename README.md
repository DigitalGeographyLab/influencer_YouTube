# Influencer YouTube

This repository accompanies a scientific paper.

**Paper title:** From nature’s non-material contributions to curated experiences: A framework for understanding digitally mediated nature-based experiences and its application to YouTube influencers

**Paper DOI:** [Link to be added after publication]

## Overview

## Contents

```text
influencer_YouTube/
├── config.py                    # Shared repository paths
├── requirements.txt             # Python dependencies
├── .env.example                 # Configuration template
├── LICENSE
├── scripts/
│   ├── data_preprocessing/      # Cleaning and influencer identification
│   ├── multimodal_analysis/     # Pipeline, utilities, tools, and SLURM jobs
│   └── data_analysis/           # Agreement, evaluation, RQ1, and RQ2 notebooks
└── data/
    ├── preprocessing/           # Raw and processed metadata
    ├── multimodal/              # Transcripts, captions, chunks, indexes, and labels
    └── analysis/                # Annotations, comments, and sentiment products
```

**Note on data availability:** Raw YouTube data and files containing video or channel IDs are excluded in accordance with YouTube's API policies. The repository provides the code, scripts, and documentation used in the study.

## Environment and dependencies

- Python 3.10 or newer.
- FFmpeg for audio extraction and transcription.
- The original computations ran on [CSC Roihu](https://www.roihu.csc.fi/public/) using NVIDIA GH200 GPUs (one GPU per GPU job), SLURM, and CSC Allas object storage.

Install the Python packages used by the formal scripts and notebooks:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Workflow

### 1. Data preprocessing

- **Data cleaning:** `scripts/data_preprocessing/youtube_data_cleaning.ipynb` combines the geotag and keyword collections, removes duplicate and irrelevant records, and applies multilingual nature-based tourism keyword filtering.
- **Influencer identification:** `scripts/data_preprocessing/youtube_influencer_identification.ipynb` aggregates channel engagement, compares selection criteria, applies manual exclusions, and selects the influencer sample.

### 2. Multimodal analysis

The scripts are numbered in execution order:

- `01_transcribe_videos.py` transcribes speech with Whisper.
- `02_detect_shots_and_extract_keyframes.py` detects shots and extracts keyframes.
- `03_clip_dedup.py` removes near-duplicate keyframes using CLIP.
- `04_frame_captioning.py` captions shot-bundled keyframes with a vision-language model.
- `05_align_fuse_chunks.py` aligns transcripts and captions into fused chunks.
- `06_privacy_scrub_chunks.py` redacts personal information from fused text.
- `07_build_taxonomy_rag_index.py` builds the activity and experience retrieval indexes.
- `08_ensemble_label_chunks.py` labels chunks with six LLMs.
- `09_aggregate_video_labels.py` aggregates chunk labels into video-level ensemble votes.

See the [multimodal analysis guide](scripts/multimodal_analysis/README.md) for detailed stages and SLURM reference submissions.

### 3. Data analysis

- `01_inter_rater_agreement.ipynb` compares manual activity and experience annotations using exact agreement, Jaccard similarity, per-label agreement, Cohen's kappa, and Krippendorff's alpha.
- `02_llm_performance_evaluation.ipynb` evaluates model and ensemble labels using label volume, precision, recall, F1, and vote-threshold comparisons.
- `03_rq1_activities.ipynb` answers research question 1: What activities do influencers engage in, and how does audience attention vary across different activities?
- `04_rq2_experience_type.ipynb` answers research question 2: What digitally mediated nature-based experiences do influencers represent, and what influencer types can be identified based on these representations?

## Configuration

Shared paths are defined in `config.py`; multimodal models and processing parameters are in `scripts/multimodal_analysis/common/config.py`.

## Citation

[Citation details to be added after publication.]

## License

This repository is licensed under the [MIT License](LICENSE).
