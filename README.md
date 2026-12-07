# video-search

Local semantic search over a video library. Videos are split into clips, and each clip's frames, speech transcript and on-screen text are embedded together. Natural-language queries then return ranked clips with timestamps. Everything runs on one machine: no cloud APIs and no LLM at query time.

**Status:** Phase 0 (environment and model feasibility) done; Phase 1 (working pipeline and search page) in progress. See [`spec/build-plan.md`](spec/build-plan.md).

## Planned stack
- WSL2 (Ubuntu) + CUDA, Python, FFmpeg
- faster-whisper (speech), RapidOCR with PP-OCR models (on-screen text), Qwen3-VL-2B-Instruct (visual captions), Qwen3-VL-Embedding-2B (fused clip embeddings)
- SQLite + FTS5 + sqlite-vec for hybrid keyword/vector search
- FastAPI service with a browser UI on the Windows side

## Requirements and setup
- Windows 11 with WSL2 (Ubuntu) and an NVIDIA GPU with a recent driver (CUDA in WSL). The models are sized to a 16 GB VRAM budget; no separate CUDA toolkit is needed.
- FFmpeg in WSL (`sudo apt install ffmpeg`) and [uv](https://docs.astral.sh/uv/).
- `uv sync` creates `.venv` with Python 3.12 and the pinned CUDA 12.6 PyTorch build. Model weights download on first use (about 10 GB, or 14 GB with the optional reranker).
- Optional: VLC on Windows, used for opening a video at a timestamp.
- OCR models are small ONNX files that RapidOCR downloads from ModelScope on first use. The per-script models (Cyrillic, Arabic, Korean, ...) download only when a video needs them.

## Ingest (work in progress)
`videosearch ingest [--limit N] [--until HH:MM] [--skip-captions] [-v]` processes finished files in the inbox folder. Each stage runs over the whole batch before the next one starts, and records when it is done, so an interrupted run resumes where it stopped:

1. **probe**: duration, size and codecs (ffprobe).
2. **transcribe**: speech-to-text with word timestamps and spoken language (faster-whisper), with a guard against invented text on silence or music.
3. **segment**: files up to 60 s are one clip; longer files are split at shot cuts and sentence ends into 15–60 s clips.
4. **ocr**: on-screen text from 2–4 keyframes per clip and its language. Text in scripts the default model can't read is read again with the matching script model.
5. **thumbs**: one thumbnail per clip.
6. **embed**: one 2048-d vector per clip from its frames (2 per second, at most 32, long side at most 768 px) plus its speech and on-screen text (Qwen3-VL-Embedding-2B). Captions are not used, so embedding never waits for them. Vectors go to sqlite-vec and to an `embed.npy` sidecar (so the index can be rebuilt without the GPU). A keyword index (FTS5, word and trigram) over transcript, on-screen text, caption and file name is kept in step automatically. Files already in the library from before this stage are filled in with `videosearch embed [--limit N] [--until HH:MM]`; `videosearch status` shows how many are missing.
7. **caption**: a short visual description of each clip (Qwen3-VL-2B-Instruct on 8 frames). Optional: `--skip-captions` makes a large import about twice as fast, and `videosearch caption [--limit N] [--until HH:MM]` adds the missing captions later to files already in the library. `videosearch status` shows how many are missing.

Results go to SQLite (`data/library.db`) and per-video JSON sidecars and thumbnails (`data/sidecars/<sha256>/`). Finished files move to the library folder, exact duplicates are recorded, and failed files move to `<inbox>/_failed/` with a log. Search and the web UI come in the next steps.

Stopping early: `--until 07:00` stops the run at that time (the next 07:00), and Ctrl-C asks it to stop (press it again to abort at once). Either way the run stops after the file it is working on: files that finished every stage move to the library, and the rest stay in the inbox and continue from where they were on the next run.

## Contributing / repo hygiene
This is a public repo. Secrets and personal or machine-specific details are never committed.

1. Install [gitleaks](https://github.com/gitleaks/gitleaks#installing).
2. Enable the pre-commit hook: `git config core.hooksPath scripts/hooks`. It also requires `user.email` to be your GitHub noreply address.
3. Optional: copy `.gitleaks.local.example.toml` to `.gitleaks.local.toml` and list your own usernames, hostnames, etc. The hook then blocks them too.
4. Copy `config.example.toml` to `config.toml` for local settings. It is git-ignored.
