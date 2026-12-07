# Local Video Semantic Search — Build Plan

_Status: Phases 0 and 1 done; Phase 2 in progress (embedding, index, search, the service, the web page and the Start shortcut done; model idle-unload done in the service); Phase 3 under way: the composed embedding text (visual caption, audio notes, speech, on-screen text) and meaning-first search (keyword retriever only for quoted phrases) are adopted into the default pipeline, and the upgrade command brings existing libraries up to date._

## 1. Goal

Search a local video library with natural-language queries. A search returns the best-matching videos, ranked, with the matched time range. Everything runs locally on one machine. All controls (ingest, search, open file) happen from a web page in the Windows browser.

A query should be able to match any of these:

| Query type | Example | Covered by |
|---|---|---|
| Visual | "a cat jumping onto a kitchen counter" | video embedding (frames plus the clip's visual caption) |
| Spoken | "where someone says 'that's not how this works'" | transcript (embedded; keyword index for quoted lines) |
| On-screen text / captions | "the clip with the caption 'Q3 roadmap'" | OCR text (embedded + keyword index) + VLM reads frames |
| Exact strings | names, quotes, usernames, watermarks (put the phrase in quotes) | keyword index (FTS5), joins the search for quoted phrases |
| Non-speech sound (optional) | "applause", "a door slamming", a specific song | audio embedding (Phase 4) |

**Expected content:** a large library (thousands of files or more) of mostly short clips, from seconds to a few minutes long. Clips often have burned-in caption text, music and sound effects. Most speech and on-screen text is English, but other languages appear. OCR and sound matter as much as visuals and speech.

**Constraints**
- No LLM is used when searching.
- No cloud APIs.
- All models must have licenses that allow commercial use (Apache-2.0 or MIT).
- No custom Windows application. The Windows side uses a browser and a shortcut.

## 2. Key design decisions

1. **Embed clips with their speech and on-screen text in one pass.** Qwen3-VL-Embedding takes each clip's video frames plus its text (visual caption, audio notes, transcript, OCR text; see decision 9) as one interleaved input and returns one vector. This replaces the earlier draft's LLM-fusion step.
2. **Keep both retrievers, lead with the vector.** The vector retriever is the default search; an FTS5 keyword search is merged in with reciprocal rank fusion (RRF) when the query asks for exact words (decision 10), and the top results can optionally be reranked.
3. **Store raw extractions on disk.** Save transcripts, OCR text and clip boundaries as JSON per video. Switching models then only requires re-embedding.
4. **Load one model at a time during ingestion.** Each stage runs over a batch, then unloads its model. This keeps peak VRAM within a 16 GB budget.
5. **Run the engine under WSL2 (Ubuntu) with CUDA**, not native Windows.
6. **One long-running local service owns the database and the GPU.** It serves the web UI and search API, runs an ingest job queue, and launches Windows programs (Media Player, VLC, Explorer) through WSL interop.
7. **Videos stay on the Windows drive; the index stays in WSL.** Files remain visible and playable in Explorer. SQLite is kept off `/mnt/c`, where it has locking and speed problems.
8. **Detect language per video**, for both speech and on-screen text, and store it.
9. **The visual caption is part of the embedding input, and required.** Every clip gets a visual description at ingest (Qwen3-VL-2B-Instruct, 8 frames, greedy, up to 140 new tokens): the people or characters, what they do, the setting, the type of footage and a brief quote of meaningful on-screen text (no handles or watermarks). It sees the frames only, never the transcript or the audio notes, and a sentence that names its inputs is dropped. It is embedded together with the audio notes, the speech (with its language), an English translation of non-English speech and the on-screen text (format: `Description:`, `Audio:`, `Speech (<Language>):`, `Speech (English translation):`, `On-screen text:`, empty parts left out), and it also feeds the keyword index and the results page. The caption, translate and audio stages are therefore part of `pipeline_version`; redoing any of them redoes the embedding. The English translation comes from Whisper `large-v3` (translate task, non-English speech only), not from the captioner. Evidence (Phase 3, 23 descriptive queries on a small test library): every variant with the visual caption in the vector beat the speech-and-text baseline (Recall@1 83% to 87-91%). Speech summaries and translations written by the small captioner were dropped: it invents and mistranslates (see Phase 3); Whisper's own translation was adopted instead.
10. **Descriptive queries come first.** Most searches describe what happens in a video rather than quote what is said, so the default search is meaning-only: the vector retriever alone. The keyword retriever (BM25, with its term-coverage gate and weight 0.5 in the fusion) takes part only when the query contains a `"quoted phrase"`, which is how a user asks for exact words (names, handles, quoted lines); `[search] keyword_mode` can switch it to `"always"` or `"never"`. Word hits hurt every composed variant on descriptive queries (a clip sharing one common word with the query outranked the one that matched in meaning), and the quoted case keeps exact strings fully served. A first user test showed why speech still matters: a query about what people were excited about was answered by the transcript, not the visuals, which is why the transcript stays in the embedding text.

## 3. Target environment

| Item | Requirement |
|---|---|
| GPU | NVIDIA, CUDA-capable, **16 GB VRAM budget**, bf16 support (Ampere or newer) |
| RAM | 32 GB recommended |
| OS | Windows 10/11 with WSL2 (Ubuntu) |
| Players | System default video player (primary), VLC (fallback, and for seeking to a time) |

Laptop GPUs may slow down under sustained load. Plan for large ingestion runs to happen in batches or overnight.

## 4. Component choices

| Role | Primary choice | License | Est. VRAM | Notes / fallback |
|---|---|---|---|---|
| Decode / frames / audio | FFmpeg | LGPL/GPL | — | |
| Shot detection | PySceneDetect (`AdaptiveDetector`) | BSD-3 | CPU | TransNetV2 if cuts are poor; skipped for short files |
| Speech-to-text + spoken language ID | faster-whisper `large-v3-turbo` | MIT | 2.2 GB (measured) | WhisperX for word timestamps / speaker labels |
| Speech translation (non-English speech to English) | faster-whisper `large-v3`, `translate` task | MIT | about 3 GB weights; loaded only for batches with non-English speech | `large-v3-turbo` is not trained to translate (it mostly re-transcribes). Ingest stage `translate`, back-filled with `videosearch translate` |
| OCR | RapidOCR (ONNX Runtime) with PP-OCRv6 small models, on CPU; PP-OCRv5/v4 script models for re-runs | Apache-2.0 (Arabic text needs `python-bidi`, LGPL, used as an unmodified library) | 0 (CPU) | PaddleOCR mobile models (Phase 0: PaddlePaddle 3.3 oneDNN crash, server models 10× slower) |
| Text language ID | `lingua-py` on OCR text (language only above a length/confidence floor; script re-runs are decided per text box, see §6 Languages) | Apache-2.0 | CPU | fastText `lid.176` is faster but its model is CC-BY-SA, so it is excluded |
| Visual captions | Qwen3-VL-2B-Instruct (8 frames, ≤ 140 tokens, greedy, visual prompt) | Apache-2.0 | 4.0 GB weights, 4.7 GB peak (measured) | ~2.6 s per clip (measured); required ingest stage, part of the embedding text |
| Sound tags + audio notes | AST fine-tuned on AudioSet (`MIT/ast-finetuned-audioset-10-10-0.4593`, 527 labels) through `transformers`; ffmpeg `ebur128` for loudness; speech rate from the Whisper word timestamps | BSD-3-Clause (model card: `license: bsd-3-clause`) | 0.6 GB peak (measured) | ~0.2 s per clip on GPU (1.5 s on CPU). Ingest stage `audio`, back-filled with `videosearch audio`; the notes line is part of the embedding text |
| **Clip embedding** | **Qwen3-VL-Embedding-2B** (2048-d) | Apache-2.0 | 4.0 GB weights; 5.2 GB peak at 32 frames (measured) | 8B does not fit at bf16; only revisit with 8-bit quant |
| Reranker (query time) | Qwen3-VL-Reranker (2B) | Apache-2.0 | 4.0 GB weights; both models loaded ≈ 8 GB, 8.6 GB peak (measured) | Off by default; keep only if eval shows gain. Text-only mode needs captions to judge visual queries (every clip has one now). Phase 0: text-only candidates (transcript + OCR) cost ~33 ms each (top 50 ≈ 1.6 s); frames + text cost ~0.6 s each (top 50 ≈ 31 s), too slow for interactive use. Loads in ~3 s from cache |
| Audio-event embedding (optional) | Ovis-Omni-Embedding-3B | Apache-2.0 | ~7 GB + activations | Phase 4 only; joint video+audio input not clearly documented |
| Metadata + keyword search | SQLite + FTS5 | Public domain | CPU | |
| Vector search | sqlite-vec for storage; vectors also held in RAM as a matrix for queries | Apache/MIT | CPU | FAISS `IndexFlatIP`/HNSW if >~1M clips or too slow |
| Service / API | FastAPI + uvicorn, bound to `127.0.0.1` | MIT/BSD | — | |
| Web UI | Plain HTML/JS page served by the service | — | — | Installable as a browser "app" (PWA) for its own window |

**Rejected:**
- **Clipstral (Mistral Multimodal Embed):** no audio, OCR is out of scope, and it takes one modality per pass. It is still a good visual-only fallback.
- **Jina v5-omni:** non-commercial license and weak video retrieval.
- **Twelve Labs Marengo:** API only.
- **LLM fusion (earlier draft):** slow ingestion and not needed, since the embedding model fuses frames and text itself. (VLM captions came back as a separate stage after Phase 0; see decision 9.)
- **Native Windows app / tray app:** not needed; the browser page covers all controls. Revisit only if the browser flow feels lacking.

VRAM figures marked "measured" come from Phase 0; the rest are estimates from parameter counts.

**Embedding input limits (Phase 0):**
- The input-length cap (8,192 tokens) binds long before VRAM does. A frame at 768 px on the long side costs ~170 tokens (the model merges frame pairs). 32 frames ≈ 5.8k tokens; 64 frames ≈ 10.7k tokens, which overflows.
- Frame size is set at extraction time by FFmpeg. With transformers 5 the processor does not apply the per-frame pixel cap, so the extracted size is what the model sees.
- The reference helper pads short clips to its frame count by repeating the last frame, so the frame count is set per clip (at most the frames available, rounded down to an even number).
- Throughput: 16 frames + text ≈ 0.8 s per clip, 32 frames ≈ 1.5 s (GPU, bf16, SDPA attention).

## 5. Architecture

```
Windows                                        WSL2 (Ubuntu)
───────────────────────────────────            ──────────────────────────────────────────
<videos>\inbox\    (drop files)  ◄───────────► videosearch service (FastAPI, 127.0.0.1:8700)
<videos>\library\  (processed)                  ├─ owns SQLite DB + GPU
                                                ├─ ingest job queue (one job at a time)
Browser → http://localhost:8700 ──────────────► ├─ search API + web UI + thumbnails
  search, ranked results, preview               ├─ streams video (HTTP range) for preview
  "Open" / "Open at 0:12" / "Show in Explorer" ►└─ launches default player / vlc.exe / explorer.exe
Start-menu shortcut (.bat) → starts service + opens browser
```

```
INGEST (per batch of files from the inbox, stage-by-stage; every stage is required)
video file
 ├─ wait until size is stable (still copying? skip for now)
 ├─ hash (sha256) ─► same hash already indexed? record as duplicate (see §6)
 ├─ probe ─────────► ffprobe: duration, fps, resolution, codecs
 ├─ transcribe ────► ffmpeg 16 kHz mono WAV ─► faster-whisper ─► spoken language + timestamped transcript
 ├─ segment ───────► whole file = 1 clip if ≤ 60 s; else PySceneDetect shots ─► merge/split
 ├─ translate ─────► non-English speech only: audio ─► faster-whisper large-v3 (translate task) ─► English text per clip (translation.json)
 ├─ ocr ───────────► keyframes (2–4 per clip) ─► RapidOCR ─► deduped OCR text ─► text language
 ├─ thumbs ────────► one thumbnail per clip
 ├─ audio ─────────► transcript + ffmpeg audio ─► AST sound tags, speech rate, loudness ─► audio notes (audio.json)
 ├─ caption ───────► 8 frames per clip ─► Qwen3-VL-2B-Instruct ─► visual caption (frames only)
 └─ embed ─────────► frames @2 fps, max 32/clip, long side ≤ 768 px
                       │
                       ▼
     Qwen3-VL-Embedding-2B( frames + "Description: …\nAudio: …\nSpeech (<Language>): …\nSpeech (English translation): …\nOn-screen text: …" )
                         │
                         ▼
                  clip vector (2048-d)
 Write: SQLite (videos, clips, FTS5 text, vectors) + JSON sidecars + thumbnail
 Move file: inbox\ ─► library\        (on failure: inbox\_failed\ + error log)

UPGRADE (files already in the library; `videosearch upgrade`, POST /api/upgrade)
 out-of-date translate ─► out-of-date audio ─► out-of-date caption ─► embed (redone when any of them was redone)
 one model at a time, from the sidecars and the library file; files never move

QUERY (online, no LLM)
query text
 ├─ Qwen3-VL-Embedding-2B (query instruction) ─► vector kNN over in-RAM matrix (top 100)     (always)
 ├─ FTS5 BM25 over transcript + OCR + caption  ─► keyword hits (top 100)       (only when the query has a "quoted phrase")
 └─ [Phase 4] Ovis text embedding ─► audio kNN (top 100)
        ▼
 vector only; with a quoted phrase: keyword hits gated by term coverage ─► RRF merge (vector 1.0, keyword 0.5)
        ▼
 relevance cutoff ─► [optional] reranker on top 50 ─► group by video
        ▼
 ranked results: thumbnail, file name, time range, caption, snippet (highlighted for keyword hits, else the first ~200 characters), languages, score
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
- **Manual trigger only.** The inbox is scanned and ingested only when the user asks:
  - the **Ingest now** button on the web page (the main way)
  - the CLI command `videosearch ingest`, for scripting and debugging

  There are no timed or background scans, so nothing touches the inbox until the user starts a run.
- **Batches:** each run takes a limit, either a number of files (`--limit 500`) or a time budget (`--until 07:00`), and stops cleanly at the end of the current file. The UI exposes the same options. A large first import is then a series of runs. Within a batch, each stage runs over all files before its model unloads, so model loading is paid once per batch rather than once per file.
- **No deferred captions.** Every stage is required: the caption is part of the embedding text, so a clip is not searchable until it has one. Files already in the library are brought up to date with `videosearch upgrade [--limit N] [--until HH:MM]` (also `POST /api/upgrade` and the page button "Upgrade library (N out of date)"), which runs the out-of-date translate, audio, caption and embed stages in that order with the job lock and stop handling; `status` shows the out-of-date counts per stage. The single-stage back-fill commands (`translate`, `audio`, `caption`, `embed`) also redo files whose stage version is old.
- **Pause / resume:** stopping a run never leaves half-written state. Per-stage `done` markers let the next run continue where the last stopped.
- **No live folder watching.** inotify does not see changes made from Windows on `/mnt/c`, so the inbox is scanned only when a run starts. The page can show a count of files waiting in the inbox, but it does not ingest them by itself.
- **Partial copies are skipped.** A file is ready once its modified time is more than `stable_seconds` (~2 minutes) old. Measured: a Windows copy allocates the full file size at the start (so size can't show progress), keeps the modified time at "now" while writing, and sets the source's original time when it finishes. Finished copies are therefore ready at once, and downloads wait the 2 minutes. The file is re-checked after hashing, and skipped if it changed.
- **Name collisions** in `library\` get a numeric suffix (`name (2).mp4`).
- **Moves and renames in Explorer are tolerated.** The DB stores the sha256, and `videosearch rescan` (also a button on the Ingest page) re-matches moved or renamed files by hash (quick check by size + mtime first), marks files that are gone as missing (hidden from search, index kept) and lists unknown library files as unindexed; it never moves or deletes files, and only the inbox is ingested.
- The UI shows queue status, progress, last run and errors.

### Duplicates
- **Exact duplicates** (same sha256 as an indexed file) are not re-processed. The new copy still moves to `library\` and is recorded with `duplicate_of` pointing at the original.
- The web UI flags them:
  - a **Duplicate** badge on results
  - an **Exact duplicates** section on the **Manage** tab listing each group, every file as a card with a playable preview, Open / Show in Explorer / Copy path
  
  Deleting stays a manual action in Explorer; the service never deletes files.
- **Near-duplicates:** re-encoded, resized or lightly edited copies have different hashes but nearly identical clip vectors. They are flagged as "possible duplicate" when the video-level similarity is at least a measured threshold (`[duplicates] near_threshold`, default 0.90) and the durations are within `near_min_duration_ratio` (0.5).
  - Video-level similarity: for each clip of A the best cosine to any clip of B, averaged; the same for B against A; the smaller of the two.
  - Candidates come from per-video mean vectors (nearest 10 above threshold - 0.10), and only those get the exact score.
  - It runs after an ingest or upgrade that embedded something (new videos against all), by `videosearch neardup [--all]` and as a job.
  - Pairs are stored (`near_duplicates`) and shown as a badge on results and as a section of the Manage tab, with a "Not a duplicate" button whose answer is kept. Nothing is hidden from search and no file is touched.

### Languages
- **Speech:** faster-whisper detects the language per file. For files with mixed languages, detection runs per segment and each video stores its main language plus any others found.
  - **No VAD filter on short files.** Phase 0 showed Silero VAD drops sung vocals entirely (a song with clear lyrics produced no transcript) and trims short exclamations. Audio is passed to Whisper as a NumPy array from the FFmpeg WAV.
  - **Hallucination guard instead.** Without VAD, Whisper emits stock phrases ("Thank you.") on silence and noise, but with low language confidence (~0.3, against ≥ 0.87 on every real sample). A transcript is discarded and the language stored as "unknown" when language probability is below ~0.5, or when the whole transcript is a known stock phrase.
  - Filenames are indexed too; they often carry the key words when speech is misheard.
- **On-screen text:** the default PP-OCR model (PP-OCRv6 small) covers Chinese, Japanese and Latin-script languages. Text in other scripts (Cyrillic, Arabic, Korean, Devanagari, Thai, Greek, Tamil, Telugu, Georgian) is still detected, but the default model reads it as empty text or Latin-looking junk. So the re-run is decided per text box, not from language ID: a box whose reading is unsure (score < 0.9, or far fewer characters than the box width suggests) is read again with each script model (RapidOCR ships these). The new reading replaces the default only if it is mostly letters of that script and scores clearly higher (≥ 0.1). On rendered test captions every script was recognised, and stylised English captions were kept. To bound the cost, only the first 3 frames of a file with unsure boxes try every script; later frames try only the scripts already found.
  - **Text language:** lingua-py on the file's deduplicated OCR text. On short Latin-script strings it is unreliable (a two-word caption scored 0.21; a platform watermark with a user handle was labelled Shona at 0.71). Handles, URLs and platform names are removed first, and a text language is stored only with ≥ 20 letters and confidence ≥ 0.5; otherwise "unknown".
- **Search:** Qwen3-VL-Embedding is multilingual, so English queries can match other-language content through the vector path. FTS5 uses `unicode61 remove_diacritics 2`, plus a second `trigram` index so CJK text, which has no spaces, is still keyword-searchable.
- **UI:** results show detected languages, and a filter limits results by language.

### Search
- **Meaning first:** by default only the vector retriever runs; the keyword retriever joins when the query has a "quoted phrase" (`[search] keyword_mode`: `quoted` (default), `always`, `never`). The page's search box says so.
- **Fast path:** the service keeps the embedding model loaded (~4 GB VRAM) and all clip vectors in RAM (float16; ~4 KB per clip, so 100k clips ≈ 400 MB). A warm text query embeds in ~25 ms on GPU, so end-to-end latency is dominated by search and page rendering.
- **Idle unload:** the model unloads after ~15 idle minutes (configurable, or never) and reloads in ~5 s on the next query (measured).
- **During an ingest run,** queries embed on CPU (~0.25 s warm in fp32, ~1 s for the first; ~8 GB RAM) instead of competing for the GPU.

### Results page
- Top ~20 matches, best first. Each shows a thumbnail, file name, matched time range, the clip's visual caption, and a snippet: for a keyword hit the matched transcript/OCR/caption text with the query terms highlighted, otherwise the first ~200 characters of the transcript, OCR text or caption.
- Results are grouped by video ("+2 more matches in this video"). For short clips this is usually one match per file.
- Hover or click plays an in-page preview from the matched time (browser-playable formats only: MP4/H.264, WebM).
- Buttons per result:
  - **Open:** opens the file in the system default video player (on current Windows, the Media Player app).
  - **Open at 0:12:** opens VLC at the matched time with `--start-time`. The default player (Media Player) has no command-line seek, so VLC is the fallback for this. For short clips, plain **Open** is usually enough.
  - **Show in Explorer:** runs `explorer.exe /select,"<path>"`, which opens the library folder with the file highlighted.
  - **How programs are launched:** through `powershell.exe Start-Process`, with the Windows path passed in an environment variable (`WSLENV`). Phase 0: calling `explorer.exe /select,` directly from WSL fails, because interop wraps the whole argument in quotes. Calling `vlc.exe` directly opens an extra console window. Passing the path through an environment variable keeps emoji, accents and curly quotes intact.
  - **Copy path**.

### Launching and the Windows side
- A Start-menu/desktop shortcut runs a `.bat` that starts the service in WSL (if not running) and opens `http://localhost:8700`.
- Edge/Chrome "Install this site as an app" gives the page its own window and taskbar icon with no extra code.
- Autostart: a systemd user unit starts the service when the distro boots (`videosearch autostart`); an optional generic Startup shortcut starts WSL at Windows login and keeps it running.

### Security
- The service binds to `127.0.0.1` only.
- The open-file endpoints accept clip/video IDs only, never raw paths or commands. Paths are converted with `wslpath -w` from DB records.

## 7. Clip segmentation rules

- **Files ≤ 60 s (most of the expected content): the whole file is one clip.** No scene detection.
- Longer files:
  - Start from scene-detection shots.
  - Merge adjacent shots shorter than 15 s (at 5 s a fast-edited 90 s sample gave 12 clips of 7–11 s; at 15 s, 5 clips of 17–21 s).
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
      translation.json       # English text of non-English speech: segments + per-clip text, model
      captions.json          # visual caption per clip + model, prompt, uncleaned text
      audio.json             # per clip: language, speech rate, loudness, sound tags, notes line
      exp/                   # experiments only: caption2.json, caption_visual.json, speech_summary.json, <variant>.npy + .json (safe to delete)
      embed.npy              # float16 clip vectors, one row per clip index
      embed.json             # model, revision, settings, frames used per clip
      thumbs/<clip_idx>.jpg
    logs/
```

**SQLite tables (draft):**
- `videos(id, sha256, path, size, mtime, duration, fps, width, height, codec, speech_lang, speech_lang_prob, text_lang, ingested_at, pipeline_version, status, duplicate_of)`
- `clips(id, video_id, start_s, end_s, transcript, translation, ocr_text, caption, thumb_path)` (the translation is not in the FTS tables)
- `clips_fts` (FTS5 `unicode61` over `transcript`, `ocr_text`, `caption`, file name) and `clips_fts_tri` (FTS5 `trigram`)
- `clip_vec(clip_id, embedding float[2048])` (sqlite-vec)
- `audio_vec(...)` (Phase 4)
- `jobs(id, kind, started_at, finished_at, status, limit, counts, error)`
- `meta(key, value)`: model names, revisions, embed dims, instruction strings

`pipeline_version` changes whenever a model, prompt or preprocessing setting changes (the embedding text format is hashed into the embed stage version). Stale files are then brought up to date with `videosearch upgrade`, which redoes only the out-of-date stages (translate, audio, caption, embed) without re-running speech-to-text or OCR.

## 9. Phases

### Phase 0: Environment and feasibility (no app code)
- Set up WSL2 Ubuntu with CUDA. Use a Python 3.11/3.12 venv (uv). Install FFmpeg.
- Load each model alone and record peak VRAM and throughput on a small sample set (short clips plus one longer video): Whisper, OCR (CPU), Qwen3-VL-Embedding-2B, the reranker, and Ovis.
- Confirm Qwen3-VL-Embedding's interleaved video+text input works as documented. Find the frame/pixel limits that stay under ~12 GB.
- Measure query-embedding latency on GPU (warm), on CPU, and cold model load time.
- Language: test Whisper language ID on short clips (it is less reliable under ~5 s of speech), and OCR on non-English and stylized caption text. Check `lingua-py` accuracy on short OCR strings.
- Confirm WSL interop: launching `wmplayer.exe` and `vlc.exe --start-time` with a Windows path, and `explorer.exe /select,`. Check whether Media Player accepts any start-time option.
- Check whether the video folders are synced by OneDrive (files-on-demand placeholders would trigger downloads or fail to read).
- Estimate per-file ingest time to size batches for a large library.
- **Exit criteria:** every model runs, the VRAM/latency table has measured numbers, no OOM at the chosen frame caps, and all three Windows launch actions work from WSL.
- **Progress:**
  - [x] Environment: uv-managed Python 3.12 venv, CUDA 12.6 PyTorch, FFmpeg 8 (CPU decode beats NVDEC for short clips).
  - [x] Per-model measurements on a 10-clip sample set (mixed languages, 5–105 s): Whisper, OCR (RapidOCR chosen), lingua, Qwen3-VL-Embedding, reranker, captioner. Results are folded into §4, §6 and the Risks table.
  - [x] Interleaved video + text embedding confirmed; frame cap set (32 frames, 768 px).
  - [x] Query latency: GPU warm, CPU and cold load measured.
  - [x] Windows interop: default player, VLC `--start-time` and `explorer.exe /select,` all work via `Start-Process` with Unicode file names; Media Player has no start-time option (VLC handles "Open at time").
  - [x] OneDrive check: the video folders are not redirected into OneDrive; files are plain local files.
  - [x] Per-file ingest estimate (35 s average clip): decode ~0.4 s, Whisper ~1.1 s, embedding ~1.5 s, caption ~2.5 s on GPU; OCR ~1.5 s on CPU in parallel. About 5.5 s per clip (~650/hour), ~3 s with captions deferred (~1,100/hour). Reading from the Windows drive adds ~0.1 s per clip, so no local copy is needed. To confirm on the first real batch.
  - Skipped until Phase 4: Ovis-Omni-Embedding (sound events).

### Phase 1: Extraction pipeline
- Inbox scan with stable-file check, hashing, duplicate detection, probing, segmentation, Whisper (with language ID), OCR (with language ID and re-run), visual captions, JSON sidecars, and moving files to `library\` or `_failed\`.
- Batch limits (count / time budget), resumable and idempotent, with a per-stage `done` marker.
- **Exit criteria:** ~20 sample files (including a duplicate and a non-English one) dropped in the inbox produce correct clips, transcripts and languages with accurate timestamps, end up in `library\`, and a re-run does nothing.
- **Progress:**
  - [x] Package skeleton: config loading, SQLite schema with migrations, `videosearch init` / `status`, pytest suite.
  - [x] Inbox scan, stable-file check, hashing, exact-duplicate detection, ffprobe stage, stage-major runner with per-stage markers (resume, retry of failed files, rename between runs), moves to `library\` / `_failed\` with a `.log`, `--limit`.
  - [x] Segmentation (whole file ≤ 60 s; PySceneDetect `AdaptiveDetector` on OpenCV for longer files, ~2.5 s per 100 s of video; `clips.json` + `clips` rows). Sentence-end splitting reads `transcript.json`, so the Whisper stage runs before segmentation. Redoing a stage resets the stages after it.
  - [x] Whisper stage: transcript with word timestamps, spoken language, hallucination guard (`transcript.json`; discarded text is kept there for review). Clip rows get the transcript words whose midpoint falls inside the clip. On the 10 samples: RTF ≈ 0.046 including decode (~1.6 s per 35 s clip), all languages detected at p ≥ 0.89. Per-segment detection of extra languages (`speech_langs`) is not done yet.
  - [x] OCR stage: 2–4 keyframes per clip (a frame identical to the previous one is not re-read), per-box script re-run, deduplicated text per clip, text language (`ocr.json`, `clips.ocr_text`, `videos.text_lang`). Detection is capped at 960 px and each model uses 4 CPU threads (all cores per model was slower and erratic): ~0.3 s per frame, so ~1 s per 35 s clip. On the 10 samples, text language matched the visible captions and watermark-only files were "unknown". None of the samples has non-Latin on-screen text; the script re-run was checked on generated videos in the exit-criteria run.
  - [x] Thumbnail and caption stages. A thumbnail per clip (middle frame, 480 px, `sidecars/<sha>/thumbs/<idx>.jpg`, ~26 KB, ~0.15 s per clip). Made at ingest rather than when a result is first shown, so results pages load at once and still show thumbnails for files moved later. Windows' own thumbnails are not used: they are one per file rather than per clip, not always present, and hard to read from WSL. Captions use 8 evenly spaced frames per clip from one ffmpeg pass (~0.1–0.6 s), Qwen3-VL-2B-Instruct greedy, ≤ 120 tokens: ~2.2 s per clip, 4.4 GB peak (`captions.json`, `clips.caption`). `ingest --skip-captions` leaves them out; `videosearch caption` back-fills files in the library and `status` shows how many are missing. Optional stages are not part of `pipeline_version`. On the 10 samples: ingest without captions 49 s, then back-fill of 16 clips 50 s including the model load. _(Superseded in Phase 3: captions are now required, run before `embed` and are part of its input; see the adoption entry there.)_
  - [x] `--until HH:MM` time limit (next occurrence, local time) for `ingest` and `caption`. The first Ctrl-C asks the run to stop; a second one aborts at once. Both checks run before each file at each stage, so a run stops at the end of a file's stage: files that finished every stage move to `library\`, the rest stay in the inbox with their stage markers and resume on the next run (job status `stopped`). ffmpeg/ffprobe run in their own process group, so a terminal Ctrl-C does not kill a decode and fail the file. A single long file can still run past the time limit by the length of its current stage.
  - [x] Exit-criteria run: 21 files (10 real samples in English, Japanese, Spanish and Arabic, one exact duplicate, and 10 generated: Arabic, Cyrillic, Korean and Japanese on-screen text, a 100 s file with four hard cuts, no audio stream, portrait VP9/webm, HEVC/mkv, a 0.6 s mov and a truncated mp4). First run stopped with Ctrl-C during OCR, second with `--until` (two files done), third finished the rest with captions only; a fourth did nothing. Result: 19 done (29 clips; the long file split at its cuts), 1 duplicate, the truncated file in `_failed\` with its log. Spoken languages matched; Whisper's "Thank you." on test tones was discarded by the guard. The OCR script re-run read all four non-Latin scripts. Korean text came out "unknown": 17 Hangul syllables were under the 20-letter floor for a text language, so Han, kana and Hangul now count as 3 letters each (OCR stage v2). Library INFO lines and the model-loading progress bar no longer reach the console (the log file keeps them).

### Phase 2: Embedding, index, service and web UI
- Embed fused clips, then write SQLite, FTS5 (both tokenizers) and sqlite-vec.
- FastAPI service: search (vector + FTS + RRF), ingest trigger with batch options and job status, video streaming, thumbnails, open/explorer actions.
- Web page: search box, ranked grouped results, preview, Open / Open at time / Show in Explorer, Duplicate badge and Duplicates view (now the Manage tab, Phase 5), language filter, Ingest now with progress.
- Start shortcut (`.bat`) and model idle-unload.
- CLI equivalents (`videosearch ingest --limit N`, `videosearch search "…"`) for scripting and debugging.
- **Exit criteria:** from Windows only, drop files in the inbox, click Ingest now, search, and open a result in Media Player.
- **Progress:**
  - [x] Embedding stage and index. `embed` runs after `thumbs` and before the optional `caption` stage, and does not depend on captions. A stage can now list what it `needs`: redoing `embed` leaves captions alone, back-filling captions leaves vectors alone. Input: 2 fps, 4 to 32 frames (even, never more than the source has; very short clips sample faster), 768 px long side, plus `Speech: …` and `On-screen text: …` (empty parts omitted). Text is cut to 1,500 tokens, and cut further if a clip would still exceed 8,192. The file name is not embedded (it is searched through FTS; the Phase 0 input did not have it), a choice to revisit in Phase 3. Vectors are L2-normalised and stored as float16 sidecars plus a sqlite-vec `clip_vec` table (float32). Migration 2 adds `clips_fts` (`unicode61 remove_diacritics 2`), `clips_fts_tri` (`trigram`) and `clip_vec`; triggers keep both FTS tables in step with transcript, OCR text, caption and file name, and delete a clip's vector with the clip. Existing clips are indexed by the migration. `meta` records model, revision, dims and the query and document instructions; model and preprocessing settings are hashed into the stage version, so `pipeline_version` changes with them. `videosearch embed [--limit N] [--until HH:MM]` back-fills the library; `status` shows missing embeddings. Measured on a 19-file, 29-clip test library (13 clips at 32 frames): 0.64 clips/s including the model load (about 1.5 s per 32-frame clip), 5.6 GiB peak VRAM allocated, no failures. Hand-made text queries ranked the expected files first (visual, spoken-topic and on-screen-script queries). Trigram search needs at least 3 characters, so one or two CJK characters match only through the vector path. _(Superseded in Phase 3: captions are now required, run before `embed` and are part of its input; see the adoption entry there.)_
  - [x] Search (vector kNN, FTS5 BM25, RRF), CLI `search`. **Ranking revision (meaning first, words as a boost):** a user test with a long natural-language query showed the right video first in the vector list and an unrelated video last, but that video shared a single common word with the query, ranked first in the keyword list and, appearing in both lists with equal weights, won the fusion. Also, with a small library every query returned every video. Fixes: (1) *keyword gate*: a keyword hit joins the fusion only if the clip matches a quoted phrase or covers enough distinct content terms (all for 1-2 terms, at least half, rounded up, for 3+); coverage is counted per clip by one FTS5 MATCH per term and index (word and trigram) restricted to the ≤ 200 candidate clips, a term counting once; (2) RRF weights default to vector 1.0, keyword 0.5 (`[search] keyword_weight`); (3) *relevance cutoff*: raw cosine is kept per clip and returned as `similarity`; a clip without a gated keyword hit is dropped if its cosine is below 0.30 or more than 0.12 below the query's best (`min_similarity`, `similarity_margin`; **provisional, tune in Phase 3**, since good matches were about 0.4-0.5 cosine with the runner-up often 0.1 lower). An empty list is a valid answer; `all=1` / `--all` / "Show weaker matches" disable the cutoff; the API also reports `hidden` (clips dropped). Page and CLI show the similarity instead of the RRF score. Known limit: coverage is only computed for the top 100 BM25 hits per index. Original item: `search.Searcher` is a long-lived object for the service: all clip vectors of searchable videos in RAM as float16 (`refresh()` reloads after an ingest), a lazily loaded query embedder on a chosen device (`cuda` or `cpu`; `set_device()`, `unload()`, `unload_if_idle()`, `last_used`) and a `reranker` hook that is off. Vector retriever: cosine by chunked matrix product (float16 storage, float32 maths, about 0.4 s per 100k clips), top 100. Keyword retriever: FTS5 BM25 on `clips_fts` plus `clips_fts_tri` for terms of 3+ characters, top 100 each; a clip's keyword rank is the better of its word and trigram rank, so the two indexes count as one retriever against the vector one. The MATCH expression is built only from quoted tokens (a quoted phrase stays a phrase); tokens are OR-ed so BM25 puts clips with more and rarer terms first while partial matches still appear; common English function words are dropped from the keyword query when other terms remain (without that, "a cat" matched every caption through "a"). RRF with k = 60 and per-retriever weights (default equal), then grouping by video: the best clip gives the rank, the other matching clips are attached as "more matches". Filters (status `done`, no duplicate records, language on speech or text) apply before truncation. A duplicate record never appears; its original does, with `has_duplicates` and the copies' paths. Snippets come from FTS5 `snippet()` with «terms» for keyword hits (escape before using as HTML), else the first ~200 characters. Each result carries RRF score and per-retriever ranks. Measured on the 29-clip test library, warm: GPU about 25 ms per query (embedding dominates, keyword part under 1 ms), CPU (fp32) about 330 ms; model load 5 to 6 s on either device. The embedder now loads in fp32 on CPU.
  - [x] FastAPI service (`videosearch serve`, `service.py`, `winopen.py`, `joblock.py`). API: `/api/search`, `/api/languages`, `/api/duplicates`; jobs `POST /api/ingest`, `/api/backfill`, `/api/jobs/stop`, `GET /api/jobs/current`, `/api/jobs`; `/api/status`; media `/api/thumb/{clip_id}`, `/api/video/{video_id}` (Starlette `FileResponse` answers Range with 206; content types fixed per extension), `/api/path/{video_id}`; open actions `POST /api/open/{video_id}`, `/api/open_at/{clip_id}?t=`, `/api/explorer/{video_id}`. The web folder is served at `/` (placeholder page). One job at a time in a background thread with its own connection; `Ingest` takes an optional `progress` callback (stage, files done/total, current file; errors in it never stop a run) and the CLI is unchanged. **One job across processes:** an `flock` on `data/job.lock` taken by the service jobs and by the CLI `ingest`/`caption`/`embed` (HTTP 409 or exit code 3 when busy; the OS drops it if the holder dies). While a job runs the query embedder switches to CPU, afterwards the index is reloaded and the model returns to the GPU; a background task unloads the model after `idle_unload_minutes`. `Searcher` got a lock so `refresh()` cannot swap the arrays mid-search. Windows launches use `powershell.exe Start-Process` with constant scripts and the path, VLC path and start time in environment variables listed in `WSLENV` (path via `wslpath -w`); the launcher is injectable and tests check the exact command and environment without starting anything. Security: loopback bind enforced at start-up, `Host` allow-list (DNS rebinding), foreign `Origin` refused on POST, job bodies reject unknown fields, open endpoints take ids only. Dev dependency `httpx2` (Starlette's test client; plain `httpx` is deprecated there). Measured on the 29-clip test library: warm search 26 ms embedding on GPU (about 30 ms per request), first query 7.7 s (model load), status 2 ms warm, thumbnail 8 ms, Range request answered 206 with the exact bytes. The launch commands have not been run for real yet (needs a manual check from the browser page).
  - [x] Web page: `src/videosearch/web/` (`index.html`, `app.js`, `util.js`, `style.css`, `manifest.webmanifest`, `icon.svg`), plain JS with no build step and no external requests. Search with URL-kept query, language filter and result count; results with thumbnail, time range, caption, highlighted snippet (text is put in the page with `textContent`; never `innerHTML`), duplicate badge, expandable extra matches; hover/click video preview with an unplayable-format fallback; Open / Open at / Show in Explorer / Copy path with inline errors; Duplicates tab; Ingest tab (status, options, back-fill, progress, Stop, 409 message, recent jobs; polling 1.5 s while a job runs, 4 s idle, 15 s when hidden; a finished job re-runs the search). Installable manifest with an SVG icon (no service worker; PNG icons and PWA polish came in Phase 5). A snippet cut from the caption is shown once, as the highlighted caption. Page assets are sent with `Cache-Control: no-cache` so an update shows without a hard reload. Checked in headless Edge against the test library (search results, highlights, Duplicates and Ingest tabs render with no console errors); hover preview, clipboard and live job progress still need a check by hand.
  - [x] Autostart (moved up from Phase 5): `videosearch autostart install|remove|status` (`autostart.py`). Default: a systemd user unit (`videosearch serve`, `Restart=on-failure`) enabled with `enable --now` plus `loginctl enable-linger` (allowed for one's own user without root; the command stops with a message if refused). `--wsl-at-login` adds the generic Startup shortcut "Start WSL.lnk" (`conhost.exe --headless wsl.exe -d <distro> --exec sleep infinity`, created through PowerShell `WScript.Shell`, no admin, no script file) and starts it hidden once; an existing equivalent shortcut is left untouched. `remove` deletes only the unit (the shortcut stays unless `--include-wsl-startup`). Start-up stays light, covered by a test: no model loaded, no job, no inbox scan or ingest; the query model loads on the first search and unloads when idle. Runners and folder lookups are injectable. Not run for real yet. Services started by systemd do not have the Windows folders on PATH (interop itself works), so the launcher falls back to the standard System32 locations for `powershell.exe`.
  - [x] Start shortcut. `videosearch shortcut [--out DIR] [--start-menu] [--desktop] [--distro] [--project]` (`shortcut.py`) generates the `.bat` from the environment (distro from `$WSL_DISTRO_NAME`, refuses without it unless `--distro`; checkout path, config in use, port from `[search]`) into the git-ignored data folder by default; Start Menu / Desktop folders are looked up with `powershell.exe [Environment]::GetFolderPath` plus `wslpath -u` through an injectable resolver. A plain `.bat` (CRLF, no icon) was kept rather than a `.lnk`. It checks `/api/status` with `curl.exe`; if down it runs `start "Video search service" /min wsl.exe -d <distro> --cd <project> -- <project>/.venv/bin/videosearch --config <cfg> serve --port <port>`, polls for 60 s (message and pause on timeout), then opens `http://localhost:<port>/`. The service lives as long as its minimized window, which also keeps WSL awake; `serve` prints "Video search running at ... close this window to stop" first. `.venv/bin/videosearch` is called directly (no `uv run`, so nothing syncs). `%` in paths is doubled, quotes and newlines are refused. Template for hand editing: `scripts/windows/videosearch-start.example.bat`; `.gitignore` excludes other `.bat` files. Checked from WSL piece by piece (not the whole `.bat`, which would open windows): the `wsl.exe ... serve` command line starts the service (also with spaces in the paths), and `cmd.exe /c curl.exe` sees it ready on 127.0.0.1 and localhost. Not yet run end to end by double-click.
  - [x] **Live test from Windows (2026-12-07, on the test library):** the user ran the checklist from the browser. Checked afterwards in the index and service log: Ingest now took two prepared files (a re-encode with the same name as a library file and a mirrored copy) through every stage in about 32 s; the same-name file was kept as its own video under a numbered name with the original untouched; both were flagged as possible duplicates (0.98 and 0.99) and "Not a duplicate" kept its answer across a full re-check; an exact-duplicate group survived a rename; Rescan found a rename and a move into a subfolder (2 files hashed), hid a deleted file and restored a file put back; the service had autostarted 3 s after WSL started. The Windows launch actions (Open, Open at in VLC, Show in Explorer, Copy path), the preview and the app install were done by the user without a reported problem. Phase 2 exit criteria met.

### Phase 3: Evaluation and tuning
- Build an eval set of ≥30 queries with known correct answers, split across *visual*, *spoken*, *on-screen text*, *exact string* and *non-English content*.
- Metrics: Recall@5, Recall@10 and MRR, overall and per query type.
- Progress:
  - [x] Eval harness: `videosearch eval QUERIES.txt [--variants ...] [--json PATH]` (`eval.py`, example file `eval/queries.example.txt`, tests in `tests/test_eval.py`). Query file `query | expected ; alternative` with optional type prefix; expected videos matched by a forgiving file-name pattern (case, NFKC and punctuation ignored); unmatched or ambiguous patterns are reported by line and skipped. Per query: rank of the first correct video with the cutoff off, whether it survives the cutoff, wrong videos shown with it on. Aggregates: Recall@1/5/10, MRR, overall and per type, plus precision of what is shown. Variants `hybrid`, `vector`, `keyword`, `hybrid_equal` run over cached query vectors; a `Variant` can supply its own vector matrix and rerank function for the experiments below (not implemented yet). The searcher got three evaluation hooks (`retrievers`, `matrix_override`, `query_cache`) that the service does not use.
  - [x] Baseline on the 29-clip test library, 23 descriptive queries (10 videos): hybrid Recall@1 83%, @5 100%, @10 100%, MRR 0.90; vector only Recall@1 83%, MRR 0.91; keyword only Recall@1/@5/@10 57%, MRR 0.57 (precise but misses 43%); keyword weight 1.0 identical to 0.5 on this set. With the cutoff on the correct video is always kept, but the library is so small that about 2.5 wrong videos are still shown per query (precision of shown results about 27%), so the cutoff cannot be tuned on this set. Misses come from vocabulary gaps (abbreviation vs spelled-out, a verb vs its noun), a query naming content the clips do not contain, and a competing clip whose on-screen text shares the topic. The set is too small and too uniform (descriptive only, no non-English or exact-string queries) to choose between variants; extend it before tuning.
  - [x] Experiment: audio notes and richer captions in the embedding input. Motivation: a descriptive query about how people spoke (fast, excited, in a named language) ranked the right clip second, because neither the caption (the captioner sees frames only) nor the vector input said anything about speed, energy or the spoken language. Built to be measured with `eval` before anything changes in the default pipeline.
    - *Audio notes* (`audio.py`, ingest stage `audio` after `thumbs`, `audio.json`; `videosearch audio [--limit N] [--until HH:MM]` back-fills; `status` shows how many are missing). Per clip: the spoken language as an English name; speech rate from the Whisper word timestamps (characters/s for ja, zh, yue, ko, words/s otherwise, over the time covered by speech: words less than 0.6 s apart form one run; no rate under 3 s of speech or under 6 units, and no "slow" under 10 units: a short shouted line with stretched words is not slow; vocals the tagger hears as sung - Music or a singing label at 0.60 or more with the strongest speech label under half of it - are described as "singing in <Language>" with no rate and no "excited"), mapped to slow / normal / fast / very fast with per-family upper bounds (CJK 3.5 / 6 / 8 chars/s; others 1.8 / 3.3 / 4.2 words/s; module constants); ffmpeg `ebur128` integrated loudness, loudness range and highest momentary loudness, labelled quiet (below -30 LUFS), normal or loud (above -16 LUFS); an "excited" flag for speech with a shout, yell or scream tag, or loud with a momentary peak of at least -10 LUFS, or fast with a peak of at least -12 LUFS (a heuristic); sound tags from AST (BSD-3-Clause) on 16 kHz mono windows of up to 10 s, maximum probability per label, kept at 0.30 or more (0.50 for alarm-like and one-off sounds: siren, explosion, gunshot, bang, doorbell, knocking, slamming, phone ringing, car horn, thunder, beeping, boing, whoosh) and mapped from a curated subset of AudioSet labels to plain words (plain Speech, room, noise and similar generic labels dropped). The notes line looks like `fast, excited speech in <Language>; loud; laughter`; a normal rate or loudness is left out. The stage is back-fillable, not part of `pipeline_version`, and no other stage lists it in `needs`, so adding or redoing it never re-embeds or re-captions anything. Measured on the 29-clip test library: about 0.2 s per clip on GPU (1.5 s on CPU), 0.6 GB peak VRAM, 12.5 s wall for the whole back-fill including start-up and model load.
    - *Caption 2* (`experiment.py`, `videosearch experiment caption2`): the same captioner and the same 8 frames, but the prompt also carries the transcript (cut at a word boundary to 700 characters, with the language name), the on-screen text (300 characters) and the audio notes, and asks for 2-3 sentences with fixed rules (visible things only; speech summarised from the transcript, in English; sound and mood only as the sound facts say, nothing when there are none; no names that are in no input; never mention the inputs); the audio notes go in as a short list of facts. A post-check then drops sentences that mention the inputs, state mood, loudness or pace the notes do not carry, name something found in no input, repeat an earlier sentence or are cut off, and keeps at most four; at most 160 new tokens, greedy. Written to `exp/caption2.json` together with the prompts; `captions.json` and `clips.caption` are never touched. 2.8 s per clip, 4.7 GB peak VRAM, 8.6 s model load.
    - *Experimental vectors* (`videosearch experiment embed --name audio|rich`): same frames and settings as the embed stage, different text part. `audio` = `Speech (<Language>): ...`, `On-screen text: ...`, `Audio: <notes>`; `rich` = `Description: <caption2>`, `Audio: <notes>`, `Speech (<Language>): ...`, `On-screen text: ...`. Written to `exp/<variant>.npy` (float16, one row per clip index) and `.json` (settings and the text each clip got); resumable, with `--limit`, `--until` and `--force`. 1.4 s per clip, about 6.0 GB peak VRAM, 5 s model load. All experiment commands take the job lock and load one model at a time.
    - *Eval variants*: `audio` and `rich` (vector retriever only, to be read against `vector`) and `audio_hybrid` and `rich_hybrid` (with the normal keyword retriever, against `hybrid`), through the `Variant.matrix` hook. Rows are matched to clips through the video hash and clip index; a clip without experimental vectors is an error, never a silent mix. The keyword index is unchanged (caption 2 is not indexed). The default variant list stays the four baseline ones.
    - *Result on the 23-query descriptive set (29 clips):* Recall@1 hybrid 83%, vector 83%, audio 74%, rich 91%, rich_hybrid 87%; MRR 0.895, 0.906, 0.870, 0.957, 0.928; Recall@5 and @10 are 100% for all. Precision of shown results 27%, 29%, 35%, 32%, 30%. `rich` fixed two of the four baseline misses outright and `audio` moved one up; the motivating query still ranks second in every variant, though the cosine gap to the leader shrank from 0.07 to 0.01-0.02. One query is 4 points of Recall@1 here, so this is a signal to check on a larger and more varied set, not a decision; `audio` alone lost two queries the baseline answered.
    - *Tightened (second run):* the first caption 2 stated mood or sound that no input supported, echoed a doubtful sound tag, guessed an app name from a screenshot, contradicted the notes ("fast-paced" next to a "slow" rate) and sometimes talked about its inputs; sung lyrics counted as speech and a short shouted line with stretched words got a "slow" rate. These were addressed in the audio notes (sung vocals described as singing, no rate for short speech, 0.50 threshold for alarm-like tags; stage version 3) and in the caption prompt and post-check. Result on the same 23 queries and 29 clips, after re-running the audio back-fill, caption 2 and the `rich` vectors: Recall@1 hybrid 83%, vector 83%, rich 83%, rich_hybrid 83%; MRR 0.895, 0.906, 0.913, 0.899; precision of shown results 27%, 29%, 33%, 31%; mean wrong videos shown 2.7, 2.4, 2.0, 2.2. The earlier gain (Recall@1 91%, MRR 0.957) is gone: part of it came from the invented mood text and the leaked phrases that the tightened prompt and post-check remove, and the post-check also drops sentences that quote on-screen text. `rich` is at best level with the baseline here (two queries up, two down), so it was not adopted into the default pipeline. A third run changed the post-check to work at clause level (supported mood words kept, unsupported ones cut out with their clause, "The on-screen text reads ..." rewritten instead of dropped, only real leaks such as "transcript" or "audio notes" dropped) and asked the prompt for one sentence summarising the speech and a brief quote of meaningful on-screen text: Recall@1 hybrid 83%, vector 83%, rich 83%, rich_hybrid 83%; MRR 0.895, 0.906, 0.906, 0.895; precision of shown 27%, 29%, 32%, 30%. Level with the baseline again, below the first run (91%, MRR 0.957), so `rich` stays an experiment.
    - *Composed (fourth run):* the single rich call was replaced by separate, simpler pieces, each checked on its own. (1) A visual caption (`videosearch experiment caption-visual`, `exp/caption_visual.json`): the same 8 frames, a prompt that asks for people, actions, setting, type of footage and a brief quote of meaningful on-screen text (no handles or watermarks), no transcript and no audio notes; the only post-check drops a sentence that names the inputs; 140 new tokens, greedy. 2.6 s per clip, 4.7 GB peak VRAM. (2) A speech summary (`videosearch experiment speech-summary`, `exp/speech_summary.json`): a text-only call to the same model with the clip's transcript (cut to 1,500 characters) and its language name, asking for 1-2 English sentences; 80 new tokens, greedy; clips without a transcript get no summary; sung vocals (audio notes say singing) use a lyrics prompt and the result is prefixed "Song lyrics in <Language>:". 1.3 s per clip over the clips with speech, 4.3 GB peak VRAM. (3) The audio notes are used as they are. Embedding text for `composed`: `Description: <visual caption>`, `Speech summary: ...`, `Audio: <notes>`, `Speech (<Language>): ...`, `On-screen text: ...` (empty parts omitted); `composed_novis` is the same without the Description line. `videosearch experiment embed --name composed|composed_novis`: 1.4 s per clip, 6.0 GB peak VRAM. Eval variants `composed`, `composed_novis` (vector only) and `composed_hybrid`. Result on the same 23 queries and 29 clips: Recall@1 hybrid 83%, vector 83%, rich 83%, composed 91%, composed_novis 83%, composed_hybrid 87%; MRR 0.895, 0.906, 0.906, 0.957, 0.895, 0.928; precision of shown results 27%, 29%, 32%, 34%, 33%, 32%; mean wrong videos shown 2.7, 2.4, 2.2, 1.9, 2.0, 2.1. `composed` moved three queries up and one down against `vector`; the summary alone (`composed_novis`) is level with the baseline, so the visual description carries the gain. Claim check on a sample: visual statements were mostly right (people, clothing, setting, quoted on-screen text), with some role mix-ups and unverifiable action details; speech summaries followed the transcript but could loop, garble a proper noun, or add an emotional reading the transcript does not hold, and a mis-transcribed word is summarised as heard. One query is 4 points of Recall@1, so this is a signal, not a decision; nothing was adopted into the default pipeline.
    - *Composed without the speech summary (fifth run):* `composed_nosum` is `composed` minus the `Speech summary:` line (needs only the visual caption and the audio notes); eval variants `composed_nosum` and `composed_nosum_hybrid`. Same 23 queries and 29 clips: Recall@1 87% (vector 83%, composed 91%), MRR 0.928 (0.906, 0.957), precision of shown results 37% (29%, 34%), mean wrong videos shown 1.7 (2.4, 1.9); with the keyword retriever added: Recall@1 83%, MRR 0.899, precision 35%, wrong 1.9. Against `vector`, `composed_nosum` moved three queries up and two down; against `composed`, one query down. The summary line adds about one query of Recall@1 and a little MRR but costs some precision; nothing was adopted.
    - *Composed with an English rendering of non-English speech only (sixth run):* `composed_tr` keeps the `composed` text but its summary line is `Speech summary (English): ...` and exists only for clips whose spoken language is not English (English, unknown-language and empty-transcript clips get none). `videosearch experiment speech-tr` (`exp/speech_tr.json`): text-only call to the same model; the prompt asks for at most 2 short plain English sentences of what is said and what it is about, with no feelings, tone, mood or intentions unless the words say them, no added facts and no preamble (sung vocals: one sentence, prefixed "Song lyrics in <Language>:"); greedy, repetition penalty 1.15, 60 new tokens; post-check keeps at most 2 sentences, drops a cut-off last fragment and exact repeated sentences. 8 of 29 clips have a rendering, 1.5 s per clip, 4.3 GB peak VRAM; embedding 1.4 s per clip. Eval variants `composed_tr` (vector only) and `composed_tr_hybrid`. Same 23 queries and 29 clips: Recall@1 87%, MRR 0.935, precision of shown results 37%, mean wrong videos shown 1.7 (`composed` 91%, 0.957, 34%, 1.9; `composed_nosum` 87%, 0.928, 37%, 1.7); `composed_tr_hybrid` 83%, 0.906, 34%, 1.9. One query differs from `composed` (one rank lower) and one from `composed_nosum` (one rank higher). Claim check: the model often ignored the format and length rules (echoed section labels such as "What is said:", one over-long run-on cut off by the limit, interpretive wording such as "resilience" on a repetitive transcript) and mis-transcribed names carry through, so the line is unreliable on poor transcripts; nothing was adopted.
  - [x] **Adopted into the default pipeline** (decision by the user, after the fifth and sixth runs): the `composed_nosum` text is now the embedding input (`Description:`, `Audio:`, `Speech (<Language>):`, `On-screen text:`), the caption stage uses the visual prompt and is required, the audio stage is part of `pipeline_version`, and the search is meaning-first (keyword retriever only for quoted phrases). Stage order: probe, transcribe, segment, ocr, thumbs, audio, caption, embed; the caption needs only the segmentation, and the embedding needs probe, transcribe, segment, ocr, audio and caption. `videosearch upgrade` brought the 19-video, 29-clip test library up to date (captions 19, embeddings 19, audio already current; 2 min wall including both model loads: caption about 2.6 s per clip, embedding about 1.3 s per clip). Result on the same 23 descriptive queries: `default` (keyword retriever only for quoted phrases, so vector only on this set) and `vector`: Recall@1 87%, Recall@5 and @10 100%, MRR 0.928, precision of shown results 37%, mean wrong videos shown 1.7, identical to the earlier `composed_nosum` run (the new captions are the same greedy output as the experiment's); `hybrid` (keyword retriever on every query) Recall@1 87%, MRR 0.920, precision 34%, wrong 1.9. Before: Recall@1 83%, MRR 0.906, precision 29%, wrong 2.4 (vector); 83%, MRR 0.895, 27%, 2.7 (hybrid). The `hybrid` figures differ from the earlier `composed_nosum_hybrid` run (83%, MRR 0.899) only because the keyword index now holds the new visual captions instead of the old ones. Eval variants: `default` mirrors the search defaults; `vector`, `hybrid`, `keyword`, `hybrid_equal` keep their names and now search the live (current) vectors, so saved reports from before the change are not comparable; the experiment variants stay for later work. One query is 4 points of Recall@1, so this remains a small-sample result; the set is still descriptive-only. The speech-summary and translation variants were dropped because the small model invents and mistranslates.
  - [x] **Whisper `translate` experiment** (`videosearch experiment speech-wtr [--model large-v3|large-v3-turbo]`, variants `composed_wtr` and `composed_wtr_turbo`): the adopted text plus a `Speech (English translation): ...` line from Whisper's translate task for non-English videos, split into clips by segment midpoint. `large-v3-turbo` is not trained to translate and mostly re-transcribed in the source language, sometimes dropping clips; `large-v3` gave readable English with no invented stock phrases (names and slang sometimes misheard), at about 14 s per translated clip including a one-time model load. Result on the same 23 descriptive queries (8 of 29 clips are non-English): `composed_wtr` Recall@1 87%, MRR 0.935, precision 37%, wrong 1.7; `composed_wtr_turbo` 83%, MRR 0.913 (untranslated foreign text cost one query); the adopted text 87%, MRR 0.928. No rank changed on the queries for non-English videos. Adopted into the default pipeline by user decision, although the gain is within one query's noise (it needs a second, larger speech model at ingest, loaded only for batches with non-English speech): ingest stage `translate` (Whisper `large-v3`, `translation.json`, `clips.translation`, back-fill `videosearch translate`), stage order probe, transcribe, segment, translate, ocr, thumbs, audio, caption, embed; the embedding text gets the `Speech (English translation): ...` line right after the speech line (`embed.TEXT_FORMAT` `composed-wtr:v1`), the translation is shown on the results page and in `search` output and is not in the keyword index. Transcription keeps `large-v3-turbo`. Revisit with spoken and non-English queries in the eval set.
- Experiments:
  - fused vs. frames-only embedding
  - caption added to the embedding text or not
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
- Autostart: done early, see Phase 2.
- "Rescan library" for moved or renamed files; near-duplicate flagging; PWA install. (All done.) Playlist export was built and then removed (see below).
- Progress:
  - [x] Rescan library: `videosearch rescan [-v]` (`rescan.py`), `POST /api/rescan` as a job, and a "Rescan library" button on the Ingest page with the result shown when it ends. Database only: a video file is never moved, renamed or deleted. Walks the library recursively (skips `_failed`, hidden folders, non-video names and files newer than `stable_seconds`). A record whose stored path has the same size and mtime is unchanged and not read; a different size or mtime at that path is hashed to see whether the content is still the record's (this is what makes swapped names work). Records without their file are matched by sha256 among unclaimed files, same size and mtime first, then other files of the same size only (size is a necessary condition), and get the new path and file name (the keyword index follows); path updates go through placeholders because paths are unique. Unmatched records get the new `videos.missing` flag (migration 3 to 4; status stays `done` or `duplicate`, so the index is kept): search, languages, the upgrade and back-fills skip them, the Duplicates view marks them, `status` and `/api/status` count them. A file that reappears is restored by the next rescan, and ingesting it again from the inbox restores the record and moves the file back into the library instead of recording a hidden duplicate. Unclaimed library files are recorded as duplicates (`duplicate_of`, no move) when they match an indexed video whose own file exists, otherwise listed as unindexed (not ingested; move them to the inbox); they are hashed only if some indexed video has the same size. Takes the job lock, no models are loaded and the query model stays where it is. An original whose file is gone while a duplicate record's file remains is pointed at that copy (the duplicate row is deleted, not the file); a newly found copy of a missing original re-matches the original. Known limit: two files of the same size and mtime that swap names are not noticed. Live check on a scratch library of three generated clips: a rename, a move into a subfolder, a deletion, a new copy and an unknown file were reported correctly (3 files hashed, the unknown file of another size not read); putting the deleted file back restored it with no file read; both runs took under 0.1 s. Tests in `tests/test_rescan.py`.
  - [x] Near-duplicate flagging (`neardup.py`; migration 4 to 5 adds `near_duplicates(video_a < video_b, score, status flagged|dismissed, found_at)`, unique per pair, and `near_dup_checked`, which remembers the embed run each video was compared for). Threshold measured on a scratch library of 8 source videos (3 natural footage including a 90 s multi-clip one, a portrait one, a silent one, an exact-duplicate pair) with 5 of them copied 8 ways (crf 32 re-encode, 50% downscale, VP9/WebM, HEVC/MKV, first second trimmed, text and box overlay, 10% crop, mirror): 47 videos, 83 clips, 1,081 pairs. Original against its copy, score range per transform (n = 5 each): crf 32 0.94-0.99, half size 0.83-0.99, VP9 0.94-0.99, HEVC 0.96-0.99, trim 1 s 0.92-0.99, overlay 0.80-0.98, crop 0.83-0.99, mirror 0.90-0.99; copy against copy (140 pairs) 0.72-0.99. For the three natural-footage sources every copy pair scored at least 0.955 (median 0.975); the low ends all come from the two synthetic test-pattern sources, whose content is so uniform that the embedding barely separates them. Unrelated pairs (901): maximum 0.805, 99th percentile 0.70, median 0.29; without pairs that involve the synthetic patterns (298 pairs) maximum 0.46, 99th percentile 0.44. The 19-video test library alone (171 unrelated pairs): maximum 0.814 (a 9 s clip against a 100 s one, duration ratio 0.09, which the duration guard removes), then 0.756, 99th percentile 0.73. So there is a clean gap for natural footage (0.46 against 0.955) but not for heavily edited synthetic patterns (copies as low as 0.72 against unrelated pairs up to 0.81). Chosen: **0.90**, above every unrelated pair seen (0.81) and below every natural-footage copy (0.955); at 0.90, 141 of 180 true pairs are caught (all natural-footage ones, 108 of 108) and 0 of 901 unrelated pairs are flagged; 0.80 would catch 172 of 180 but flag 1 unrelated pair. The duration guard (0.5) is not needed for the gap; it only drops pairs such as a short clip against a long one. A mean-vector cosine was never more than 0.024 below the clip-level score of a flagged pair, so the first pass's 0.10 margin is ample. Timing: `neardup --all` on the 47-video scratch library under 0.05 s; the first pass on 20,000 synthetic 2,048-d videos, all of them as queries, 4.7 s. Runs on CPU only, no models; takes the job lock. Tests in `tests/test_neardup.py`. Known limit: a video that is a small part of a longer one is not flagged (the longer video's side scores low, and the duration guard); the exact score is symmetric.
  - [x] Manage tab (replaces the Duplicates tab; `#duplicates` still opens it). Sections: Possible duplicates (unchanged behaviour), Exact duplicates, Deleted. Possible and exact duplicates now share one file card (`renderFileCard`) with the search page's hover/click preview (`makePreview`), name, duration, resolution, size, path and Open / Show in Explorer / Copy path; missing copies show a badge and no actions. `/api/duplicates` gained thumbnail, duration, width, height, size and `video_url` per file (duplicate records borrow the original's probe data and thumbnail, same content). Deleted lists `videos.missing = 1` (`GET /api/missing`) with a static thumbnail and Forget / Forget all. User decision: forget removes the index entry and the sidecars, never files: `manage.py` deletes the video row, clips (triggers clean FTS and `clip_vec`), stages and near-duplicate rows in one transaction, then `sidecars/<sha256>/` only if no other record shares the sha256 (resolved-path check that it is a direct child of the sidecars folder). Only missing videos; an original with a present copy is refused (409, run Rescan first); takes the job lock. `POST /api/missing/{id}/forget`, `/api/missing/forget_all`, CLI `forget-missing [--yes]`. The same file dropped in the inbox afterwards ingests as new. Tests in `tests/test_manage.py`.
  - [x] Windows paths in the page (user decision): every payload with a file `path` also carries `windows_path` (`winopen.display_path`: `/mnt/<drive>/...` mapped to `<DRIVE>:\...` without a subprocess, other paths through a cached `wslpath -w`, unchanged if that fails), and the page shows only the Windows form on every card, in the Deleted list and in rescan reports, since the files live on the Windows side and the page is used from there. The command line keeps WSL paths.

## 10. Risks and open questions

| Risk / question | Mitigation |
|---|---|
| Qwen3-VL-Embedding frame memory on 16 GB | Cap frames/pixels; measure in Phase 0 |
| Fused text may dominate the visual signal (or vice versa) | Eval fused vs. frames-only; keep both vectors if needed |
| Long transcripts per clip exceed useful input length | 60 s clip cap; truncate to the first N tokens |
| OCR speed on CPU for a large library | PP-OCRv6 small via RapidOCR: ~0.3 s per frame (detection capped at 960 px, 4 threads per model); frames identical to the previous keyframe are not re-read |
| Stylized caption text (heavy fonts, outlines, emoji) hurts OCR | The embedding model also reads text from frames; check OCR quality in Phase 0 |
| Language ID unreliable on very short or music-only audio | Low-confidence results are stored as "unknown"; fall back to text language |
| Initial ingest of a large library takes days | Batch limits, time budgets, resumable stages; measure per-file cost in Phase 0 |
| GPU throttling → slow ingestion | Run overnight; resumable stages |
| Reading videos from `/mnt/c` is slower than the Linux filesystem | Read sequentially; files are small; index lives on the Linux side |
| WSL shuts down when idle, stopping the service | Shortcut restarts it; a running ingest keeps WSL awake |
| The default player (Media Player) can't seek to a time from the command line | VLC for "Open at time"; in-page preview seeks |
| Browser can't play some codecs (MKV, AVI, some HEVC) | Media Player/VLC buttons; optional low-res preview transcode later |
| Video folders synced by OneDrive | Check in Phase 0; disable "files on demand" for these folders or move them |
| Files edited in `library\` while ingest runs | Ingest only touches the inbox; library changes picked up by rescan |
| Model churn (new embedders monthly) | Sidecars + `pipeline_version` make swapping cheap |
| sqlite-vec brute-force speed at large scale | In-RAM matrix for queries; switch to FAISS HNSW behind the same interface |

**Decided**
- Inbox and library folders under the user's Videos folder, configurable.
- Processing moves files from the inbox into the library folder.
- Player: system default video player, with VLC as fallback.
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
- RapidOCR: https://github.com/RapidAI/RapidOCR
- PaddleOCR (models): https://github.com/PaddlePaddle/PaddleOCR
- PySceneDetect: https://github.com/Breakthrough/PySceneDetect
- sqlite-vec: https://github.com/asg017/sqlite-vec
- SQLite FTS5 tokenizers: https://www.sqlite.org/fts5.html#tokenizers
- WSL interop (running Windows programs from Linux): https://learn.microsoft.com/windows/wsl/filesystems#run-windows-tools-from-linux
  - [x] ~~Playlist export~~ **Removed (2026-12-07, user decision: not needed).** It was built (`.m3u8` download and "Open as playlist" from the results, `search --m3u`) and removed in the next commit: the page is used to find and open single videos, so a play-all queue added buttons and an API without a use. Recoverable from history if wanted later.
  - [x] PWA polish: PNG icons drawn from the SVG design (`icon-192.png`, `icon-512.png`, `icon-maskable-512.png` with the glyph inside the safe zone, `apple-touch-icon.png`), manifest with `id`, `scope`, `display: standalone`, theme and background colours matching the page, icons with `any` and `maskable` purposes, `<link>` tags for the icons. No service worker: Chromium (Edge and Chrome) no longer requires one for the install prompt on desktop, and a caching worker would conflict with `Cache-Control: no-cache` updates. The service sets `application/manifest+json` for `.webmanifest` explicitly. Checked: manifest and icons answer 200 with the right types; headless Edge loads the page with no console errors from the page.
