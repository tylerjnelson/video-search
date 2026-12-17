# video-search

Local semantic search for a video library. Each clip's frames, caption, speech (with English translation), on-screen text and audio notes are embedded into one vector; you search by describing what happens and get ranked videos with the matching time range. Subjects, actions, recognised names and your own tags and notes help the ranking. Everything runs on one machine, with no cloud APIs. A local web page handles search, ingest and library maintenance.

## Setup

Needs WSL2 (or Linux), an NVIDIA GPU with about 16 GB of VRAM, Python 3.12, [uv](https://docs.astral.sh/uv/) and FFmpeg.

```
uv sync
cp config.example.toml config.toml   # set [folders] inbox and library
uv run videosearch init
uv run videosearch serve             # then open http://localhost:8700
```

Models (about 30 GB) download on first use. Windows shortcut, autostart and contributor setup: [`docs/setup.md`](docs/setup.md).

## Use

- **Ingest:** put videos in the inbox, then click **Ingest now** on the Ingest tab (or run `videosearch ingest`). Finished files move into the library, sorted into subject folders. A file still being copied or downloaded is skipped until it is complete (it must sit unchanged for 10 seconds and play to its end); click Ingest again once it has arrived. **Pause** in the top bar stops a running job where its progress is saved and frees the GPU and model memory; **Resume** carries on later, even after a restart.
- **Search:** describe the scene ("a cat knocking a glass off a table"). Put exact words in quotes to also match transcripts, on-screen text and file names. Each result can be opened, opened at the matched time in VLC, or shown in Explorer.
- **Teach it:** on a result, click **✎ Add text** to add tags or notes in your own words, or **✓** to mark "this is the video I wanted" for that search. Either way, the video is found next time.
- **Browse tab:** every library video as a grid of playable previews, one section per group folder.
- **Manage tab:** duplicates, missing files, failed ingests and recent folder moves. A file that fails waits in the inbox's `_failed` folder with a `.log` saying why; move it back into the inbox to try again.

Common commands:

| Command | What it does |
|---|---|
| `videosearch status` | Inbox and index counts, stages out of date |
| `videosearch rescan` | Follow files moved, renamed or deleted in Explorer |
| `videosearch upgrade` | Redo only the out-of-date stages after an update |
| `videosearch eval FILE` | Measure search quality on your own labelled queries (format: `eval/queries.example.txt`) |

Run `videosearch --help` for the rest.

## Models

Ingest runs these one after another; details in [`spec/architecture.md`](spec/architecture.md) (sections 3.2 and 3.5).

| Step | Model |
|---|---|
| Speech and translation | Whisper large-v3, large-v3-turbo |
| On-screen text | PP-OCRv6 small (CPU) |
| Sounds | AST AudioSet tagger |
| Captions and names | Qwen3-VL-8B |
| Subjects and actions | Qwen3-VL-2B |
| Drawn characters | WD EVA02-Large tagger |
| Clip vectors and search | Qwen3-VL-Embedding-2B |

## More

- [`docs/setup.md`](docs/setup.md): requirements, install, Windows start and autostart, contributing.
- [`spec/architecture.md`](spec/architecture.md): how the pipeline, index, search, service and page work.
- [`spec/deferred.md`](spec/deferred.md): open work, values to tune, known limits.
