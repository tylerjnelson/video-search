# Local Video Semantic Search — Build Plan

_Status: planning only (nothing built yet)._

## 1. Goal

Search a local video library with natural-language queries. A search returns the best-matching videos, ranked, with the matched time range. Everything runs locally on one machine. All controls (ingest, search, open file) happen from a web page in the Windows browser.

A query should be able to match any of these:

| Query type | Example | Covered by |
|---|---|---|
| Visual | "a cat jumping onto a kitchen counter" | video embedding |
| Spoken | "where someone says 'that's not how this works'" | transcript (embedded + keyword index) |
| On-screen text / captions | "the clip with the caption 'Q3 roadmap'" | OCR text (embedded + keyword index) + VLM reads frames |
| Exact strings | names, quotes, usernames, watermarks | keyword index (FTS5) |
| Non-speech sound (optional) | "applause", "a door slamming", a specific song | audio embedding (Phase 4) |

**Expected content:** a large library (thousands of files or more) of mostly short clips, from seconds to a few minutes long. Clips often have burned-in caption text, music and sound effects. Most speech and on-screen text is English, but other languages appear. OCR and sound matter as much as visuals and speech.

**Constraints**
- No LLM is used when searching.
- No cloud APIs.
- All models must have licenses that allow commercial use (Apache-2.0 or MIT).
- No custom Windows application. The Windows side uses a browser, a shortcut and Task Scheduler.

## 2. Key design decisions

1. **Embed clips with their speech and on-screen text in one pass.** Qwen3-VL-Embedding takes each clip's video frames plus its transcript and OCR text as one interleaved input and returns one vector. This replaces the earlier draft's VLM-caption and LLM-fusion steps.
2. **Use hybrid retrieval, not a single vector index.** Combine vector search with an FTS5 keyword search, merge with reciprocal rank fusion (RRF), and optionally rerank the top results.
3. **Store raw extractions on disk.** Save transcripts, OCR text and clip boundaries as JSON per video. Switching models then only requires re-embedding.
4. **Load one model at a time during ingestion.** Each stage runs over a batch, then unloads its model. This keeps peak VRAM within a 16 GB budget.
5. **Run the engine under WSL2 (Ubuntu) with CUDA**, not native Windows.
6. **One long-running local service owns the database and the GPU.** It serves the web UI and search API, runs an ingest job queue, and launches Windows programs (Media Player, VLC, Explorer) through WSL interop.
7. **Videos stay on the Windows drive; the index stays in WSL.** Files remain visible and playable in Explorer. SQLite is kept off `/mnt/c`, where it has locking and speed problems.
8. **Detect language per video**, for both speech and on-screen text, and store it.

## 3. Target environment

| Item | Requirement |
|---|---|
| GPU | NVIDIA, CUDA-capable, **16 GB VRAM budget**, bf16 support (Ampere or newer) |
| RAM | 32 GB recommended |
| OS | Windows 10/11 with WSL2 (Ubuntu) |
| Players | Windows Media Player (primary), VLC (fallback, and for seeking to a time) |

Laptop GPUs may slow down under sustained load. Plan for large ingestion runs to happen in batches or overnight.

## 4. Component choices

| Role | Primary choice | License | Est. VRAM | Notes / fallback |
|---|---|---|---|---|
| Decode / frames / audio | FFmpeg | LGPL/GPL | — | |
| Shot detection | PySceneDetect (`AdaptiveDetector`) | BSD-3 | CPU | TransNetV2 if cuts are poor; skipped for short files |
| Speech-to-text + spoken language ID | faster-whisper `large-v3-turbo` | MIT | 2–4 GB | WhisperX for word timestamps / speaker labels |
| OCR | PaddleOCR PP-OCRv5 (run on CPU) | Apache-2.0 | 0 (CPU) | RapidOCR (ONNX) if Paddle is hard to install |
| Text language ID | `lingua-py` on OCR text | Apache-2.0 | CPU | fastText `lid.176` is faster but its model is CC-BY-SA, so it is excluded |
| **Clip embedding** | **Qwen3-VL-Embedding-2B** (2048-d) | Apache-2.0 | ~4.5 GB + 2–6 GB for frames | 8B does not fit at bf16; only revisit with 8-bit quant |
| Reranker (query time) | Qwen3-VL-Reranker (2B) | Apache-2.0 | ~5 GB | Off by default; keep only if eval shows gain |
| Audio-event embedding (optional) | Ovis-Omni-Embedding-3B | Apache-2.0 | ~7 GB + activations | Phase 4 only; joint video+audio input not clearly documented |
| Metadata + keyword search | SQLite + FTS5 | Public domain | CPU | |
| Vector search | sqlite-vec for storage; vectors also held in RAM as a matrix for queries | Apache/MIT | CPU | FAISS `IndexFlatIP`/HNSW if >~1M clips or too slow |
| Service / API | FastAPI + uvicorn, bound to `127.0.0.1` | MIT/BSD | — | |
| Web UI | Plain HTML/JS page served by the service | — | — | Installable as a browser "app" (PWA) for its own window |

**Rejected:**
- **Clipstral (Mistral Multimodal Embed):** no audio, OCR is out of scope, and it takes one modality per pass. It is still a good visual-only fallback.
- **Jina v5-omni:** non-commercial license and weak video retrieval.
- **Twelve Labs Marengo:** API only.
- **VLM caption + LLM fusion (earlier draft):** slow ingestion; only reconsider if eval shows gaps.
- **Native Windows app / tray app:** not needed; the browser page covers all controls. Revisit only if the browser flow feels lacking.

VRAM figures are estimates from parameter counts. Phase 0 measures the real values.

## 5. Architecture

```
Windows                                        WSL2 (Ubuntu)
───────────────────────────────────            ──────────────────────────────────────────
<videos>\inbox\    (drop files)  ◄───────────► videosearch service (FastAPI, 127.0.0.1:8700)
<videos>\library\  (processed)                  ├─ owns SQLite DB + GPU
                                                ├─ ingest job queue (one job at a time)
Browser → http://localhost:8700 ──────────────► ├─ search API + web UI + thumbnails
  search, ranked results, preview               ├─ streams video (HTTP range) for preview
  "Open" / "Open at 0:12" / "Show in Explorer" ►└─ launches wmplayer.exe / vlc.exe / explorer.exe
Start-menu shortcut (.bat) → starts service + opens browser
Task Scheduler (optional, timed) → wsl.exe -- videosearch ingest
```

```
INGEST (per batch of files from the inbox, stage-by-stage)
video file
 ├─ wait until size is stable (still copying? skip for now)
 ├─ hash (sha256) ─► same hash already indexed? record as duplicate (see §6)
 ├─ ffprobe ───────► duration, fps, resolution, codecs
 ├─ segment ───────► whole file = 1 clip if ≤ 60 s; else PySceneDetect shots ─► merge/split
 ├─ ffmpeg ────────► 16 kHz mono WAV ─► faster-whisper ─► spoken language + timestamped transcript
 ├─ ffmpeg ────────► keyframes (2–4 per clip) ─► PaddleOCR ─► deduped OCR text ─► text language
 └─ ffmpeg ────────► frames @1–2 fps, max 32/clip, capped pixels
                         │
                         ▼
     Qwen3-VL-Embedding-2B( frames + "Speech: … \n On-screen text: …" )
                         │
                         ▼
                  clip vector (2048-d)
 Write: SQLite (videos, clips, FTS5 text, vectors) + JSON sidecars + thumbnail
 Move file: inbox\ ─► library\        (on failure: inbox\_failed\ + error log)

QUERY (online, no LLM)
query text
 ├─ Qwen3-VL-Embedding-2B (query instruction) ─► vector kNN over in-RAM matrix (top 100)
 ├─ FTS5 BM25 over transcript + OCR            ─► keyword hits (top 100)
 └─ [Phase 4] Ovis text embedding ─► audio kNN (top 100)
        ▼
 RRF merge ─► [optional] reranker on top 50 ─► group by video
        ▼
 ranked results: thumbnail, file name, time range, highlighted snippet, languages, score
```

## 6. Usage and Windows integration

### Folders
| Folder | Default (configurable) | Purpose |
|---|---|---|
| Inbox | `%USERPROFILE%\Videos\inbox\` | Drop new files here |
| Library | `%USERPROFILE%\Videos\library\` | Processed files, moved here by the service |
| Failed | `<inbox>\_failed\` | Files that errored, plus a `.log` next to each |
| Index | `~/video-search/data/` (Linux filesystem) | DB, sidecars, thumbnails |

The real paths live in `config.toml`, which is git-ignored. `config.example.toml` is the committed template. The service creates missing folders on first run.

### Ingest flow
- **Triggers:**
  - an **Ingest now** button on the web page
  - an optional **Windows Task Scheduler** job running `wsl.exe -d Ubuntu -- videosearch ingest` (e.g. nightly, only on AC power). Task Scheduler is used rather than a timer inside WSL because it can start WSL when nothing is running.
  - a CLI command
- **Batches:** each run takes a limit, either a number of files (`--limit 500`) or a time budget (`--until 07:00`), and stops cleanly at the end of the current file. The UI exposes the same options. A large first import is then a series of runs. Within a batch, each stage runs over all files before its model unloads, so model loading is paid once per batch rather than once per file.
- **Pause / resume:** stopping a run never leaves half-written state. Per-stage `done` markers let the next run continue where the last stopped.
- **No live folder watching.** inotify does not see changes made from Windows on `/mnt/c`, so the service scans the inbox when triggered (and optionally every N minutes while running).
- **Partial copies are skipped.** A file is ready once its size and mtime have not changed for ~2 minutes.
- **Name collisions** in `library\` get a numeric suffix (`name (2).mp4`).
- **Moves and renames in Explorer are tolerated.** The DB stores the sha256, and a "rescan library" action re-matches moved or renamed files by hash (quick check by size + mtime first).
- The UI shows queue status, progress, last run and errors.

### Duplicates
- **Exact duplicates** (same sha256 as an indexed file) are not re-processed. The new copy still moves to `library\` and is recorded with `duplicate_of` pointing at the original.
- The web UI flags them:
  - a **Duplicate** badge on results
  - a **Duplicates** view listing each group, with Open / Show in Explorer for every copy
  
  Deleting stays a manual action in Explorer; the service never deletes files.
- **Near-duplicates (later, Phase 5):** re-encoded or resized copies have different hashes but nearly identical clip vectors. These are flagged as "possible duplicate" when cosine similarity is above a tuned threshold.

### Languages
- **Speech:** faster-whisper detects the language per file. For files with mixed languages, detection runs per segment and each video stores its main language plus any others found.
- **On-screen text:** PP-OCRv5's default model covers English, Chinese and Japanese. A text language-ID step runs on the OCR output. If it reports a script the default model handles poorly (e.g. Cyrillic, Arabic, Korean, Devanagari), OCR re-runs on that file with the matching PaddleOCR language model.
- **Search:** Qwen3-VL-Embedding is multilingual, so English queries can match other-language content through the vector path. FTS5 uses `unicode61 remove_diacritics 2`, plus a second `trigram` index so CJK text, which has no spaces, is still keyword-searchable.
- **UI:** results show detected languages, and a filter limits results by language.

### Search
- **Fast path:** the service keeps the embedding model loaded (~4.5 GB VRAM) and all clip vectors in RAM (float16; ~4 KB per clip, so 100k clips ≈ 400 MB). Target latency is under ~0.5 s per query without the reranker.
- **Idle unload:** the model unloads after ~15 idle minutes (configurable, or never) and reloads in ~10–20 s on the next query.
- **During an ingest run,** queries embed on CPU (~1–2 s) instead of competing for the GPU.

### Results page
- Top ~20 matches, best first. Each shows a thumbnail, file name, matched time range, and a snippet of transcript/OCR text with the query terms highlighted.
- Results are grouped by video ("+2 more matches in this video"). For short clips this is usually one match per file.
- Hover or click plays an in-page preview from the matched time (browser-playable formats only: MP4/H.264, WebM).
- Buttons per result:
  - **Open:** opens the file in Windows Media Player.
  - **Open at 0:12:** opens VLC at the matched time with `--start-time`. Windows Media Player has no documented command-line seek, so VLC is the fallback for this. For short clips, plain **Open** is usually enough.
  - **Show in Explorer:** runs `explorer.exe /select,"<path>"`, which opens the library folder with the file highlighted.
  - **Copy path**.
- Optional: export the top results as an `.m3u` playlist.

### Launching and the Windows side
- A Start-menu/desktop shortcut runs a `.bat` that starts the service in WSL (if not running) and opens `http://localhost:8700`.
- Edge/Chrome "Install this site as an app" gives the page its own window and taskbar icon with no extra code.
- Optionally, systemd in WSL starts the service when the distro boots.

### Security
- The service binds to `127.0.0.1` only.
- The open-file endpoints accept clip/video IDs only, never raw paths or commands. Paths are converted with `wslpath -w` from DB records.

## 7. Clip segmentation rules

- **Files ≤ 60 s (most of the expected content): the whole file is one clip.** No scene detection.
- Longer files:
  - Start from scene-detection shots.
  - Merge adjacent shots shorter than 5 s.
  - Split clips longer than 60 s at the transcript sentence boundary closest to the 30–45 s mark.
  - Add 1–2 s overlap at clip edges so speech isn't cut mid-sentence.
  - Static videos (few cuts) fall back to transcript-based splitting every ~30–45 s.
- Assign transcript words and OCR results to clips by timestamp.
- Very short files (< 2 s) and GIF-like loops: sample at a higher fps so there are at least ~4 frames.

## 8. Data layout

```
video-search/
  config.example.toml        # committed template
  config.toml                # real settings (git-ignored)
  data/                      # git-ignored
    library.db               # SQLite: metadata, FTS5, vectors, jobs
    sidecars/<video_sha>/
      probe.json
      clips.json             # boundaries
      transcript.json        # whisper segments + words + language
      ocr.json               # per keyframe + language
      thumbs/<clip_id>.jpg
    logs/
```

**SQLite tables (draft):**
- `videos(id, sha256, path, size, mtime, duration, fps, width, height, codec, speech_lang, speech_lang_prob, text_lang, ingested_at, pipeline_version, status, duplicate_of)`
- `clips(id, video_id, start_s, end_s, transcript, ocr_text, thumb_path)`
- `clips_fts` (FTS5 `unicode61` over `transcript`, `ocr_text`, file name) and `clips_fts_tri` (FTS5 `trigram`)
- `clip_vec(clip_id, embedding float[2048])` (sqlite-vec)
- `audio_vec(...)` (Phase 4)
- `jobs(id, kind, started_at, finished_at, status, limit, counts, error)`
- `meta(key, value)`: model names, revisions, embed dims, instruction strings

`pipeline_version` changes whenever a model or preprocessing setting changes. Stale clips are then re-embedded from the sidecars without re-running Whisper or OCR.

## 9. Phases

### Phase 0: Environment and feasibility (no app code)
- Set up WSL2 Ubuntu with CUDA. Use a Python 3.11/3.12 venv (uv). Install FFmpeg.
- Load each model alone and record peak VRAM and throughput on a small sample set (short clips plus one longer video): Whisper, PaddleOCR (CPU), Qwen3-VL-Embedding-2B, the reranker, and Ovis.
- Confirm Qwen3-VL-Embedding's interleaved video+text input works as documented. Find the frame/pixel limits that stay under ~12 GB.
- Measure query-embedding latency on GPU (warm), on CPU, and cold model load time.
- Language: test Whisper language ID on short clips (it is less reliable under ~5 s of speech), and OCR on non-English and stylized caption text. Check `lingua-py` accuracy on short OCR strings.
- Confirm WSL interop: launching `wmplayer.exe` and `vlc.exe --start-time` with a Windows path, and `explorer.exe /select,`. Check whether Media Player accepts any start-time option.
- Check whether the video folders are synced by OneDrive (files-on-demand placeholders would trigger downloads or fail to read).
- Estimate per-file ingest time to size batches for a large library.
- **Exit criteria:** every model runs, the VRAM/latency table has measured numbers, no OOM at the chosen frame caps, and all three Windows launch actions work from WSL.

### Phase 1: Extraction pipeline
- Inbox scan with stable-file check, hashing, duplicate detection, probing, segmentation, Whisper (with language ID), OCR (with language ID and re-run), JSON sidecars, and moving files to `library\` or `_failed\`.
- Batch limits (count / time budget), resumable and idempotent, with a per-stage `done` marker.
- **Exit criteria:** ~20 sample files (including a duplicate and a non-English one) dropped in the inbox produce correct clips, transcripts and languages with accurate timestamps, end up in `library\`, and a re-run does nothing.

### Phase 2: Embedding, index, service and web UI
- Embed fused clips, then write SQLite, FTS5 (both tokenizers) and sqlite-vec.
- FastAPI service: search (vector + FTS + RRF), ingest trigger with batch options and job status, video streaming, thumbnails, open/explorer actions.
- Web page: search box, ranked grouped results, preview, Open / Open at time / Show in Explorer, Duplicate badge and Duplicates view, language filter, Ingest now with progress.
- Start shortcut (`.bat`) and model idle-unload.
- CLI equivalents (`videosearch ingest --limit N`, `videosearch search "…"`) for scripting and debugging.
- **Exit criteria:** from Windows only, drop files in the inbox, click Ingest now, search, and open a result in Media Player.

### Phase 3: Evaluation and tuning
- Build an eval set of ≥30 queries with known correct answers, split across *visual*, *spoken*, *on-screen text*, *exact string* and *non-English content*.
- Metrics: Recall@5, Recall@10 and MRR, overall and per query type.
- Experiments:
  - fused vs. frames-only embedding
  - RRF weights
  - reranker on/off
  - frame caps
  - optionally Clipstral as a second visual vector
- **Exit criteria:** chosen config is recorded in `meta`, and per-type recall is acceptable (target is set after the baseline).

### Phase 4 (optional, likely worthwhile for this content): Sound events
- Add an Ovis-Omni audio vector per clip and a third retriever in RRF.
- Add *sound* queries to the eval set (sound effects, music).
- Keep it only if it improves results on that query type.

### Phase 5: Automation and polish
- Task Scheduler job for timed ingest (with setup instructions or a PowerShell script to register it).
- Optional periodic inbox scan while the service runs; optional systemd autostart.
- "Rescan library" for moved or renamed files; near-duplicate flagging; playlist export; PWA install.

## 10. Risks and open questions

| Risk / question | Mitigation |
|---|---|
| Qwen3-VL-Embedding frame memory on 16 GB | Cap frames/pixels; measure in Phase 0 |
| Fused text may dominate the visual signal (or vice versa) | Eval fused vs. frames-only; keep both vectors if needed |
| Long transcripts per clip exceed useful input length | 60 s clip cap; truncate to the first N tokens |
| PaddleOCR install friction in WSL | RapidOCR fallback; run OCR on CPU |
| Stylized caption text (heavy fonts, outlines, emoji) hurts OCR | The embedding model also reads text from frames; check OCR quality in Phase 0 |
| Language ID unreliable on very short or music-only audio | Low-confidence results are stored as "unknown"; fall back to text language |
| Initial ingest of a large library takes days | Batch limits, time budgets, resumable stages; measure per-file cost in Phase 0 |
| GPU throttling → slow ingestion | Run overnight; resumable stages |
| Reading videos from `/mnt/c` is slower than the Linux filesystem | Read sequentially; files are small; index lives on the Linux side |
| WSL shuts down when idle, stopping the service | Shortcut restarts it; Task Scheduler starts WSL for timed ingest |
| Windows Media Player can't seek to a time from the command line | VLC for "Open at time"; in-page preview seeks |
| Browser can't play some codecs (MKV, AVI, some HEVC) | Media Player/VLC buttons; optional low-res preview transcode later |
| Video folders synced by OneDrive | Check in Phase 0; disable "files on demand" for these folders or move them |
| Files edited in `library\` while ingest runs | Ingest only touches the inbox; library changes picked up by rescan |
| Model churn (new embedders monthly) | Sidecars + `pipeline_version` make swapping cheap |
| sqlite-vec brute-force speed at large scale | In-RAM matrix for queries; switch to FAISS HNSW behind the same interface |

**Decided**
- Inbox and library folders under the user's Videos folder, configurable.
- Processing moves files from the inbox into the library folder.
- Player: Windows Media Player, with VLC as fallback.
- Library is large; the initial import runs in batches.
- Language is detected per video for speech and on-screen text.
- Exact duplicates are flagged in the web UI, never deleted automatically.

## 11. References

- Qwen3-VL-Embedding / Reranker: https://arxiv.org/pdf/2601.04720v2, https://www.alibabacloud.com/blog/qwen3-vl-embedding-and-qwen3-vl-reranker-for-the-next-generation-of-multimodal-retrieval_602796
- Ovis-Omni-Embedding: https://github.com/ATH-MaaS/Ovis-Omni-Embedding
- Clipstral (fallback): https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B
- Jina v5-omni (rejected, license): https://jina.ai/news/jina-embeddings-v5-omni-multimodal-embeddings-for-text-image-audio-and-video/
- Video embedding landscape: https://mixpeek.com/guides/video-embedding-models
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
- PySceneDetect: https://github.com/Breakthrough/PySceneDetect
- sqlite-vec: https://github.com/asg017/sqlite-vec
- SQLite FTS5 tokenizers: https://www.sqlite.org/fts5.html#tokenizers
- WSL interop (running Windows programs from Linux): https://learn.microsoft.com/windows/wsl/filesystems#run-windows-tools-from-linux
