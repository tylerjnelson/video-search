# video-search

Local semantic search over a video library. Videos are split into clips, and each clip's frames, speech transcript and on-screen text are embedded together. Natural-language queries then return ranked clips with timestamps. Everything runs on one machine: no cloud APIs and no LLM at query time.

**Status:** planning. See [`spec/build-plan.md`](spec/build-plan.md).

## Planned stack
- WSL2 (Ubuntu) + CUDA, Python, FFmpeg
- faster-whisper (speech), RapidOCR with PP-OCR models (on-screen text), Qwen3-VL-2B-Instruct (visual captions), Qwen3-VL-Embedding-2B (fused clip embeddings)
- SQLite + FTS5 + sqlite-vec for hybrid keyword/vector search
- FastAPI service with a browser UI on the Windows side

## Contributing / repo hygiene
This is a public repo. Secrets and personal or machine-specific details are never committed.

1. Install [gitleaks](https://github.com/gitleaks/gitleaks#installing).
2. Enable the pre-commit hook: `git config core.hooksPath scripts/hooks`. It also requires `user.email` to be your GitHub noreply address.
3. Optional: copy `.gitleaks.local.example.toml` to `.gitleaks.local.toml` and list your own usernames, hostnames, etc. The hook then blocks them too.
4. Copy `config.example.toml` to `config.toml` for local settings. It is git-ignored.
