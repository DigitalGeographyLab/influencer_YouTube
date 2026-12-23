# Multimodal analysis

The pipeline transcribes speech, extracts and captions visual content, combines both modalities into chunks, and classifies activities and experiences with six LLMs. The final video labels are majority-vote aggregates of the six model outputs.

## Pipeline overview

| Stage | Script | Input | Output |
|---|---|---|---|
| 1. Transcription | `01_transcribe_videos.py` | Influencer video table and Allas source videos | `transcripts_whisper.jsonl` |
| 2. Shot detection | `02_detect_shots_and_extract_keyframes.py` | Allas source videos | One keyframe archive per video in Allas |
| 3. Visual deduplication | `03_clip_dedup.py` | Keyframe archives | Deduplicated keyframe archives |
| 4. Frame captioning | `04_frame_captioning.py` | Deduplicated keyframes | `frame_captions_qwen3_vl.jsonl` |
| 5. Alignment and fusion | `05_align_fuse_chunks.py` | Transcripts and frame captions | `fused_chunks_qwen3_vl.jsonl` |
| 6. Privacy scrubbing | `06_privacy_scrub_chunks.py` | Fused chunks | Privacy-scrubbed fused chunks |
| 7. Taxonomy indexing | `07_build_taxonomy_rag_index.py` | Activity and experience taxonomy CSVs | `rag_index/activities.pkl`, `rag_index/experiences.pkl` |
| 8. Chunk labeling | `08_ensemble_label_chunks.py` | Scrubbed chunks, taxonomy indexes, and video metadata | `chunk_labels/{taxonomy}/{model}.json` |
| 9. Video aggregation | `09_aggregate_video_labels.py` | Six-model chunk labels | `video_labels/{taxonomy}_vote{1..6}of6.pkl` |

Data outputs are under `data/multimodal/`. Run commands from `scripts/multimodal_analysis/`. The `sbatch` commands below are the CSC Roihu reference submissions; on other systems, invoke the corresponding Python scripts with the same arguments.

## Stage 1: Transcription

Transcribes each video with Whisper, retains segment timestamps and language information, filters likely hallucinated segments, and records speech, music/ambient, and silence proportions.

```bash
sbatch sbatch/run_01_transcribe_videos.sh
```

## Stage 2: Shot detection and keyframe extraction

Detects shot boundaries, subdivides long segments, extracts representative keyframes, and uploads one archive per video to Allas. The SLURM array reads video IDs directly from the configured influencer video CSV.

```bash
sbatch sbatch/run_02_detect_shots_keyframes.sh
```

## Stage 3: CLIP deduplication

Uses CLIP image embeddings to remove near-duplicate keyframes and updates each video's Allas archive.

```bash
sbatch sbatch/run_03_clip_dedup.sh
```

## Stage 4: Frame captioning

Groups keyframes by shot and captions each shot with Qwen3-VL. The array job writes shards; the dependent merge job consolidates them into one JSONL file.

```bash
caption_job=$(sbatch --parsable sbatch/run_04_frame_captioning_qwen3_vl.sh)
sbatch --dependency=afterok:"$caption_job" sbatch/run_04_merge_captions.sh qwen3_vl
```

## Stage 5: Alignment and fusion

Aligns transcript segments and visual captions in shot-aware windows, removes repeated captions within a window, and writes one fused text record per chunk.

```bash
sbatch sbatch/run_05_align_fuse_chunks.sh qwen3_vl
```

## Stage 6: Privacy scrubbing

Redacts contact details and person, location, organization, and miscellaneous named entities from fused text before hosted-model inference.

```bash
sbatch sbatch/run_06_privacy_scrub_chunks.sh qwen3_vl
```

## Stage 7: Taxonomy RAG indexing

Embeds the activity and experience labels and their definitions for retrieval during classification. Rerun this stage whenever either taxonomy changes.

```bash
sbatch sbatch/run_07_build_rag_index.sh
```

## Stage 8: Six-model chunk labeling

Retrieves candidate taxonomy labels for each chunk and validates each model's JSON response against those candidates. The ensemble contains Poro 2 8B and 70B, Qwen 3 8B and Qwen 3.6 27B, and Llama 3.1 8B and Llama 3.3 70B.

The three smaller models run as local GPU array jobs. Merge each model's shards after its array completes:

```bash
for model in poro2_8b qwen3_8b llama3_1_8b; do
    sbatch sbatch/run_08_ensemble_${model}.sh
done

sbatch --dependency=afterok:<array_job_id> sbatch/run_08_merge_labels.sh <model_key>
```

The three larger models run as single hosted-inference jobs and write consolidated outputs directly:

```bash
for model in poro2_70b llama3_3_70b qwen36_27b; do
    sbatch sbatch/run_08_ensemble_${model}.sh
done
```

## Stage 9: Video-level aggregation

Takes each model's union of chunk labels for a video, then writes label sets for every vote threshold from one to six. The analysis notebooks use the four-of-six threshold.

```bash
sbatch sbatch/run_09_aggregate_video_labels.sh qwen3_vl
```
