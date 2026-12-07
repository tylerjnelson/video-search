# video-search

Local semantic search over a video library. Videos are split into clips, and each clip's frames, speech transcript and on-screen text are embedded together. Natural-language queries then return ranked clips with timestamps. Everything runs on one machine: no cloud APIs and no LLM at query time.

**Status:** Phases 0 and 1 done; Phase 2 (embedding, service and web page) in progress; Phase 3 (evaluation) under way. See [`spec/build-plan.md`](spec/build-plan.md).

## Planned stack
- WSL2 (Ubuntu) + CUDA, Python, FFmpeg
- faster-whisper (speech), RapidOCR with PP-OCR models (on-screen text), Qwen3-VL-2B-Instruct (visual captions), Qwen3-VL-Embedding-2B (clip embeddings from frames plus caption, audio notes, speech and on-screen text)
- SQLite + FTS5 + sqlite-vec: vector search leads, keyword search joins for quoted phrases
- FastAPI service with a browser UI on the Windows side

## Requirements and setup
- Windows 11 with WSL2 (Ubuntu) and an NVIDIA GPU with a recent driver (CUDA in WSL). The models are sized to a 16 GB VRAM budget; no separate CUDA toolkit is needed.
- FFmpeg in WSL (`sudo apt install ffmpeg`) and [uv](https://docs.astral.sh/uv/).
- `uv sync` creates `.venv` with Python 3.12 and the pinned CUDA 12.6 PyTorch build. Model weights download on first use (about 10 GB, or 14 GB with the optional reranker). Whisper `large-v3` for the translate stage is another download of about 3 GB; it is fetched and loaded only when a batch contains non-English speech.
- Optional: VLC on Windows, used for opening a video at a timestamp.
- OCR models are small ONNX files that RapidOCR downloads from ModelScope on first use. The per-script models (Cyrillic, Arabic, Korean, ...) download only when a video needs them.

## Ingest
`videosearch ingest [--limit N] [--until HH:MM] [-v]` processes finished files in the inbox folder. Each stage runs over the whole batch before the next one starts, and records when it is done, so an interrupted run resumes where it stopped. Every stage is required:

1. **probe**: duration, size and codecs (ffprobe).
2. **transcribe**: speech-to-text with word timestamps and spoken language (faster-whisper), with a guard against invented text on silence or music.
3. **segment**: files up to 60 s are one clip; longer files are split at shot cuts and sentence ends into 15–60 s clips.
4. **translate**: English text for non-English speech (`translation.json`, `clips.translation`). Whisper `large-v3` with the `translate` task runs on videos whose spoken language is known and not English and that have a transcript (beam 5, no VAD, language forced to the detected one, stock-phrase segments dropped; each segment goes to the clip that holds its midpoint). Other videos get an empty result and never load the model, which loads on the first video that needs it and is freed afterwards. The translation is part of the embedding text and is shown on the results page and in the `search` output; it is not in the keyword index.
5. **ocr**: on-screen text from 2–4 keyframes per clip and its language. Text in scripts the default model can't read is read again with the matching script model.
6. **thumbs**: one thumbnail per clip.
7. **audio**: short audio notes per clip (`audio.json`): spoken language name, speech rate (from the word timestamps), loudness (ffmpeg `ebur128`) and sound tags (AST AudioSet tagger, BSD-3-Clause), e.g. `fast, excited speech in <Language>; loud; laughter`. Sung vocals read `singing in <Language>` (no speech rate); no rate label for under 3 s of speech or under 6 words/characters, and no "slow" under 10; alarm-like sounds (siren, explosion, gunshot, ...) need a 0.5 tagger score, other tags 0.3. The notes are part of the embedding text.
8. **caption**: a visual description of each clip from 8 frames (Qwen3-VL-2B-Instruct, greedy, up to 140 new tokens): the people or characters, what they do, the setting, the type of footage, and a brief quote of meaningful on-screen text (no handles or watermarks). It sees the frames only, never the transcript or the audio notes, and a sentence that mentions its inputs is dropped. Written to `captions.json` and `clips.caption`; it is part of the embedding text, and the page, the keyword index and the back-fill use it too.
9. **embed**: one 2048-d vector per clip from its frames (2 per second, at most 32, long side at most 768 px) plus the clip's text (Qwen3-VL-Embedding-2B), one line per part, empty parts left out (the translation line only exists for non-English speech):

   ```
   Description: <visual caption>
   Audio: <audio notes>
   Speech (<Language>): <transcript>
   Speech (English translation): <translation>
   On-screen text: <on-screen text>
   ```

   The text is cut to 1,500 tokens (and further if a clip would still exceed the model's 8,192-token input). The format is hashed into the stage version. Vectors go to sqlite-vec and to an `embed.npy` sidecar (so the index can be rebuilt without the GPU). A keyword index (FTS5, word and trigram) over transcript, on-screen text, caption and file name is kept in step automatically.

Redoing a stage redoes the ones that build on it: a new translation, caption or audio version redoes `embed` (and nothing else); the caption needs only the segmentation, so it never waits for audio or speech, and the translation needs only the transcript and the segmentation. Stages that change after files are in the library (translate, audio, caption, embed) are brought up to date with `videosearch upgrade`.

**Ingest speed** (per clip of about 35 s, GPU; the per-stage figures come from earlier measurements and the last upgrade run, not from one end-to-end run): transcribe about 1.6 s, translation about 14 s per non-English clip (including a one-time model load; none for English speech), OCR about 1 s on the CPU, thumbnail 0.15 s, audio notes 0.2 s, caption about 2.6 s, embedding about 1.4 s, so roughly 7 s per clip (about 500 clips an hour) plus loading each model once per batch. Captions cannot be skipped any more; the caption is the largest single cost, then speech.

## Upgrading a library
`videosearch upgrade [--limit N] [--until HH:MM] [-v]` brings files already in the library up to date: it runs the out-of-date back-fills in pipeline order (translate, then audio, then caption, then embed) over the first N out-of-date files, loading each model once. A stage is out of date for a file when it never ran or ran with an older version; an old translation, caption or audio version also makes the embedding out of date. A file where a stage fails skips its later stages and is tried again on the next upgrade. It takes the job lock and stops like `ingest` (`--until`, Ctrl-C). `videosearch status` shows how many files are out of date per stage (and for the whole upgrade). The single-stage commands still work: `videosearch translate`, `videosearch audio`, `videosearch caption` and `videosearch embed` (each `[--limit N] [--until HH:MM]`) redo only that stage on the files where it is missing or old. The service has the same job (`POST /api/upgrade`) and the Ingest page an "Upgrade library (N out of date)" button.

Results go to SQLite (`data/library.db`) and per-video JSON sidecars and thumbnails (`data/sidecars/<sha256>/`). Finished files move to the library folder, exact duplicates are recorded, and failed files move to `<inbox>/_failed/` with a log. Ingest and the upgrade can also be started from the web page (see Web page).

Stopping early: `--until 07:00` stops the run at that time (the next 07:00), and Ctrl-C asks it to stop (press it again to abort at once). Either way the run stops after the file it is working on: files that finished every stage move to the library, and the rest stay in the inbox and continue from where they were on the next run.

## Moving and renaming files
Files in the library folder can be moved into subfolders, renamed or deleted in Explorer. The database stores each file's sha256, and `videosearch rescan [-v]` (global `-c CONFIG` goes before the subcommand) brings it back in step. It reads only the database and the library folder (recursively, skipping `_failed`, hidden folders and files modified within `stable_seconds`) and never moves, renames or deletes a video:

- a file still at its recorded path with the same size and modified time is trusted without being read;
- a file that is gone is looked for among library files nothing points to: files of the same size (and modified time) are hashed first, then the other files of that size, and a match by sha256 updates the path and file name (renamed, moved and swapped files are all re-matched);
- an original whose file is gone while a recorded copy of it remains is pointed at that copy (the copy's record is dropped, never its file);
- a file found nowhere is marked **missing**: hidden from search and shown as such, but its index is kept, so putting the file back and rescanning makes it searchable again with no re-ingest (ingesting the same file again from the inbox does the same);
- a library file nothing points to is recorded as a duplicate if it copies an indexed video whose own file exists; any other one is listed as **unindexed**. Rescan does not ingest: move such files to the inbox.

The summary gives the counts (checked, unchanged, moved or renamed, missing, restored, new duplicates, unindexed, files read for hashing, time); `-v` lists the moved, missing and new duplicate files. `videosearch status` shows the number of missing videos. The job takes the job lock like the other jobs. The service has `POST /api/rescan` and the Ingest page a "Rescan library" button that shows the result when it finishes. Known limit: two files of exactly the same size and modified time that swap names are not noticed (the quick check passes).

## Possible duplicates
Re-encoded, resized or lightly edited copies have different hashes, so they are indexed as separate videos, but their clip vectors are nearly the same. Two videos are flagged as a **possible duplicate** when their video-level similarity is at least `[duplicates] near_threshold` (default 0.90; the score is, for each clip of one video, its best cosine to any clip of the other, averaged, taking the weaker of the two directions) and their durations are within `near_min_duration_ratio` (default 0.5, shorter over longer). A search finds candidates from per-video mean vectors first and scores only those, so it stays cheap on large libraries.

It runs by itself at the end of an ingest or an upgrade that embedded something, comparing only the new videos with the whole library. `videosearch neardup [--all] [-v]` runs it by hand (`--all` compares every video again and drops flags that no longer hold; `-v` lists the pairs), and `POST /api/neardup` (optional body `{"all": true}`) or the "Find possible duplicates" button on the Ingest page runs it as a job. Search results get a "Possible duplicate" badge (dashed, unlike the exact "Duplicate" badge); nothing is hidden. The Duplicates tab lists the pairs with thumbnails, durations, resolution, score, Open / Show in Explorer for each file and a "Not a duplicate" button (`POST /api/neardup/{pair_id}/dismiss`); a dismissed pair stays dismissed. Pairs with a missing file are not shown. Only the database changes: no video file is ever moved or deleted. `videosearch status` and `/api/status` count the flagged pairs.

## Experiments (audio notes and richer captions)
Nothing here changes the default pipeline (the default embedding text is the `composed_wtr` experiment, adopted); outputs go to `sidecars/<sha256>/exp/` and can be deleted. The audio notes come from the `audio` stage.

- `videosearch experiment caption2 [--limit N] [--until HH:MM] [--force]`: a second caption per clip from the same frames, with the transcript (and its language), on-screen text and the audio notes as a short list of sound facts in the prompt (`exp/caption2.json`; the normal caption is never overwritten). The prompt rules: describe only what is visible, summarise the speech from the transcript, state sound and mood only as the facts say (nothing when there are none), no names that are not in the transcript or on-screen text, never mention the inputs. A post-check drops sentences that leak the inputs ("transcript", "audio notes"), name something that is in no input, repeat an earlier sentence or are cut off, rewrites "the on-screen text" to "a caption on screen", and cuts mood, loudness and pace words the audio notes do not support out of their clause (a sentence with nothing supported left is dropped); the raw text and the dropped sentences stay in the JSON.
- `videosearch experiment embed --name audio|rich|composed|composed_novis|composed_nosum|composed_tr [--limit N] [--until HH:MM] [--force]`: re-embeds every clip with the same frames and a different text part (`audio`: the normal text plus an `Audio:` line and the language named in the speech line; `rich`: caption 2, audio notes, speech, on-screen text) into `exp/<name>.npy`. `rich` needs `caption2` first. `composed` needs `caption-visual` and `speech-summary` first, `composed_novis` only the latter.
- `videosearch experiment caption-visual [--limit N] [--until HH:MM] [--force]` and `videosearch experiment speech-summary ...`: pieces for the `composed` variant, built from separate simple calls: a visual-only caption from the frames (`exp/caption_visual.json`) and a text-only summary of each clip's transcript (`exp/speech_summary.json`); `composed` embeds them with the audio notes, speech and on-screen text.
- Compare with `videosearch eval QUERIES.txt --variants hybrid vector audio rich rich_hybrid` (`audio_hybrid` also exists). A clip without vectors for a variant is an error, not a silent fallback.
- Each command takes the job lock and loads one model at a time.

## Search
`videosearch search "query" [-n 20] [--lang xx] [--all] [--cpu] [--json] [--m3u FILE]` prints the best-matching videos, one match per video, best first: rank, match (cosine similarity of the query and the best clip), file name, matched time range, speech/on-screen-text language, and a one-line snippet (the matched text with the query terms in «guillemets» when a keyword hit exists, otherwise the clip's caption). `+N more` means other clips of the same video also matched; `dup xN` means exact copies of the file exist.

- **Meaning first.** Describe what you are looking for. By default the search is vector only: the query is embedded with the query instruction and compared with all clip vectors held in RAM (each built from the frames plus the caption, audio notes, speech and on-screen text), then grouped by video. Words that merely share a letter pattern with the caption do not outrank what the clip is about.
- **Quotes for exact phrases.** When the query contains a `"quoted phrase"`, the keyword retriever (FTS5 BM25 over transcript, on-screen text, caption and file name, word and trigram indexes) joins and its top 100 are merged with the vector top 100 by reciprocal rank fusion (vector weight 1.0, keyword weight 0.5, `keyword_weight` in `[search]`). Use it for names, handles, usernames and quoted lines. `[search] keyword_mode` changes this: `"quoted"` (default), `"always"` (every query, as before) or `"never"`.
- **Keyword gate:** when the keyword retriever runs, a keyword hit only takes part in the fusion when it is strong: the clip matches a quoted phrase, or matches enough of the query's content terms (stop words are not counted): all of them for queries of 1 or 2 terms, at least half for 3 or more. Terms are counted per clip over both indexes and all text columns.
- **Relevance cutoff:** a clip without a keyword hit is hidden when its cosine similarity is below `min_similarity` (default 0.30) or more than `similarity_margin` (default 0.12) below the best cosine of the query. A query that matches nothing therefore returns no results (the page says "No good matches"). Both values are provisional. `--all` (API `all=1`, page "Show weaker matches") switches the cutoff off.
- Keyword terms are OR-ed and ranked by BM25, so partial matches still show up; any text is safe to type: it never reaches FTS5 as syntax. Trigram search needs 3 or more characters, so one or two CJK characters are matched by the vector retriever only.
- **Snippets:** with a keyword hit the snippet is the matched text with the terms marked; otherwise it is the first ~200 characters of the clip's transcript, on-screen text or caption.
- `--lang ja` keeps videos whose speech or on-screen text language is `ja`. Duplicate records are not listed; the original is shown instead.
- The query embedder loads on the GPU by default; `--cpu` uses the CPU (slower, but does not need the GPU). `--json` prints every field, including per-retriever ranks and timings.

- **Playlist:** `--m3u FILE` writes the results as an extended M3U playlist instead of printing them (see Playlist export).

## Playlist export
The results of a search can be saved as a playlist: one entry per video, best match first, as UTF-8 extended M3U (use the `.m3u8` extension so players read emoji and accents in names). Each entry has `#EXTINF` (duration and file name), `#EXTVLCOPT:start-time=<s>` (the matched clip's start; VLC honours it, other players ignore it) and the file's Windows path (`wslpath -w`). Videos that are marked missing, whose file is gone, or whose path cannot be converted are left out. Three ways to get it: `videosearch search "query" --m3u playlist.m3u8`; the "Export playlist" link on the page, which downloads the current search (`GET /api/playlist.m3u?q=&n=&lang=&all=`); or "Open as playlist", which writes `playlists/last-search.m3u8` in the data folder and opens it with the configured player (`POST /api/playlist/open`, same parameters).

## Evaluation
`videosearch eval QUERIES.txt [--variants default vector hybrid keyword hybrid_equal] [--json PATH] [--cpu]` runs a file of queries with known answers and prints Recall@1/5/10 and MRR (overall and per query type), plus how many results the relevance cutoff leaves on the page and how many of them are right. The query model loads once; variants are compared on the same query vectors. The per-query table is for the first variant listed.

- **Query file:** one query per line, `query text | expected ; alternative`; `#` comments and blank lines are ignored; an optional type prefix (`spoken:`, `text:`, `exact:`, `nonenglish:`; default `descriptive`). The expected video is a distinctive part of its file name, matched case-insensitively and ignoring punctuation and quote style (against the name at arrival and the current name). A pattern that matches no video, or several different ones, is reported with its line number and that query is skipped. See `eval/queries.example.txt`; keep your own file in `local/` (git-ignored).
- **Metrics:** ranks are per video in page order. The rank of the first correct video is taken with the cutoff off (so recall is not hidden by it); "kept" is the share of queries whose correct video survives the cutoff, "prec" the share of shown results (first 20, cutoff on) that are correct, "wrong" the mean number of wrong videos shown.
- **Variants:** `default` (the search defaults: the keyword retriever only for quoted phrases), `vector` (vector retriever only), `hybrid` (vector plus keyword on every query), `keyword` (keyword retriever only), `hybrid_equal` (hybrid with keyword weight 1.0). They all search the live index, so they follow the pipeline: `vector` and `hybrid` now use the vectors of the current embedding text (the caption, audio notes, speech and on-screen text); results saved before that change used the speech and on-screen text vectors and are not comparable. The experimental vector variants `audio`, `rich`, `composed`, `composed_novis`, `composed_nosum`, `composed_tr` and their `_hybrid` forms (see Experiments) only run when asked for; `composed_nosum` is the earlier default text (no translation line) and `composed_wtr` an experiment-sidecar copy of the current one. `eval.Variant` can also carry its own vector matrix and a rerank function, which is where embedding-level experiments plug in.

## Service
`videosearch serve [--host H] [--port N] [-v]` starts the local service (default `127.0.0.1:8700`, from `[search]` in `config.toml`). It keeps the index and the query model in memory, runs ingest and back-fill jobs, and serves the JSON API and, at `/`, the web page (see Web page).

- **Search:** `GET /api/search?q=&n=&lang=&all=` (results as in `search --json`, plus `all` and `hidden`, the number of clips the cutoff dropped; `all=1` turns the cutoff off; thumbnails are URLs, snippets keep the «» markers for the page to escape and highlight), `GET /api/languages`, `GET /api/duplicates`.
- **Jobs:** `POST /api/ingest` `{limit, until: "HH:MM"}`, `POST /api/upgrade` `{limit, until}` (the out-of-date translate, audio, caption and embed stages), `POST /api/rescan` (no body; see Moving and renaming files), `POST /api/neardup` (optional `{all}`; see Possible duplicates), `POST /api/backfill` `{stage: "embed"|"caption"|"audio"|"translate", limit, until}` (unknown fields are refused), `POST /api/jobs/stop` (stops after the current file, like the first Ctrl-C), `GET /api/jobs/current` (kind, stage, files done/total, current file), `GET /api/jobs?limit=`. One job at a time: a lock file in the data folder is shared with the `ingest`, `upgrade`, `translate`, `audio`, `caption` and `embed` commands, so a command-line run and a web-started run cannot overlap (HTTP 409, or exit code 3 on the command line). While a job runs, queries embed on the CPU; afterwards the model returns to the GPU and the index is reloaded. The query model unloads after `idle_unload_minutes` without queries (0 = never).
- **Status:** `GET /api/status`: inbox files ready or still copying, library counts, files out of date per stage (`out_of_date`: translate, audio, caption, embed, and the total), model device, running job. Cheap enough to poll every few seconds.
- **Playlist:** `GET /api/playlist.m3u?q=&n=&lang=&all=` (download) and `POST /api/playlist/open` (see Playlist export).
- **Media:** `GET /api/thumb/{clip_id}`, `GET /api/video/{video_id}` (HTTP Range, so `<video>` can seek), `GET /api/path/{video_id}` (WSL and Windows path, for "copy path").
- **Open actions** (POST, database ids only): `/api/open/{video_id}` (default player), `/api/open_at/{clip_id}?t=seconds` (VLC from `[players] vlc`), `/api/explorer/{video_id}` (Explorer with the file selected). They start Windows programs through `powershell.exe Start-Process`, passing the path in an environment variable (listed in `WSLENV`) so unusual file names survive. A file that is no longer at its recorded path gives 404.
- **Security:** the service only binds to loopback and refuses other hosts. Requests whose `Host` is not `localhost`, `127.0.0.1` or `[::1]` with the configured port are rejected (DNS rebinding), and so are POSTs carrying a foreign `Origin` (other websites cannot start jobs or open files). The client never supplies paths or commands.

## Web page
Start the service and open <http://localhost:8700>. Plain HTML/CSS/JS served by the service itself (no build step, no external requests, works offline); light and dark follow the system setting, and Edge/Chrome can install it as an app.

- **Search:** one box (Enter to search), language filter, result count. The query is kept in the URL (`?q=`), so reload and back/forward work. Each result shows thumbnail, file name, matched time range, caption, the matched text with the terms highlighted, languages, a small "match 0.47" (cosine similarity; the fused score is in its tooltip), a Duplicate badge, and "+N more matches in this video" (click a time to seek the preview). When nothing passes the relevance cutoff the page says "No good matches" and offers "Show weaker matches" (the same search with `all=1`, kept in the URL).
- **Preview:** hover a thumbnail to play it muted from the matched time; click it for sound and controls. Formats the browser cannot play (some mkv, avi, HEVC) show "Preview not available, use Open".
- **Buttons:** Open (default player), Open at m:ss (VLC), Show in Explorer, Copy path (Windows path). Failures such as a moved file or VLC not configured appear next to the buttons.
- **Playlist:** next to the result count, "Export playlist" downloads the current search as an `.m3u8` file and "Open as playlist" opens it in the player.
- **Install as app:** in Edge or Chrome use "Install this site as an app" (Edge: Settings and more, Apps, Install this site as an app; Chrome: the install icon in the address bar or Cast, save and share, Install page as app). The page then has its own window and taskbar icon. The manifest (`manifest.webmanifest`) carries the name, colours and PNG icons (192 and 512 px, a maskable 512 and an apple-touch icon, drawn from `icon.svg`). There is no service worker: current Edge and Chrome do not need one to offer the install, and a caching worker would stop page updates showing at once. The installed app still needs the service to be running (see Start shortcut and Autostart).
- **Duplicates:** groups of identical files, each with Open, Show in Explorer and Copy path.
- **Ingest:** inbox files (ready / still copying), library counts, out-of-date counts per stage; Ingest now (limit, stop time), "Upgrade library (N out of date)", per-stage back-fill buttons, live progress with Stop, and recent jobs. If a command-line run holds the job lock, the page says so. When a job ends the current search is re-run.

## Start shortcut
`videosearch shortcut [--out DIR] [--start-menu] [--desktop] [--distro NAME] [--project DIR]` generates a Windows `.bat` from the current environment (WSL distro from `$WSL_DISTRO_NAME`, this checkout, the config file in use, the port from `[search]`) and prints where it wrote it. By default it goes into the data folder (git-ignored); `--start-menu` and `--desktop` write `Video search.bat` into the Windows Start Menu Programs or Desktop folder, so you can double-click it or pin it. Generated `.bat` files hold machine-specific values and are never committed.

- **What it does:** if the service already answers on `http://127.0.0.1:<port>/api/status` it just opens `http://localhost:<port>/` in the default browser. Otherwise it starts `.venv/bin/videosearch --config <config> serve` through `wsl.exe` in its own minimized console window, polls until the service answers (up to 60 seconds, then shows a message), and opens the page.
- **Closing that minimized window stops the service.** The window is also what keeps WSL from shutting the distro down while the service runs. The window's first line says so.
- It uses `curl.exe`, which ships with Windows 10 and 11.
- To edit by hand instead, copy `scripts/windows/videosearch-start.example.bat` and fill in `<distro>`, `<project>` and `<config>`.

## Autostart
Starts the web service when Windows starts, with nothing to click. WSL does not boot by itself, and systemd services do not keep a WSL instance alive (the distro stops shortly after the last process started from Windows exits), so there are two parts.

`videosearch autostart install [--config PATH] [--wsl-at-login]`
- **Service (always):** writes a systemd user unit `~/.config/systemd/user/videosearch.service` (`ExecStart=<project>/.venv/bin/videosearch --config <absolute config> serve`, `Restart=on-failure`), runs `systemctl --user daemon-reload` and `enable --now`, and turns on user lingering (`loginctl enable-linger`, allowed for your own user without root; if it is refused, the command stops and tells you) so the unit starts when WSL boots, without a login session.
- **WSL at login (only with `--wsl-at-login`):** creates the Startup shortcut "Start WSL.lnk" (target `conhost.exe`, arguments `--headless wsl.exe -d "<distro>" --exec sleep infinity`: no window, no admin rights, no script file) and starts the same command hidden once, so you need not log out. It is generic (not specific to this project), is only created if no Startup shortcut keeping the distro running exists, and an existing one is left untouched. You can do this part by hand instead: press Win+R, run `shell:startup`, choose New > Shortcut, paste `conhost.exe --headless wsl.exe -d <distro> --exec sleep infinity`, and name it "Start WSL".

Only the web service starts: no ingest (that stays manual) and no model is loaded at start-up. The query model loads on the first search and unloads after `idle_unload_minutes` without queries.

- `videosearch autostart status`: reports the two parts separately: unit enabled and active, lingering, service answering on its port; then the Startup shortcut and whether the keep-alive is running.
- `videosearch autostart remove`: disables and deletes the systemd unit. Lingering and the "Start WSL" shortcut stay (other WSL services may rely on them); it prints the shortcut's path so you can delete it by hand. `--include-wsl-startup` also stops the keep-alive and deletes the "Start WSL.lnk" shortcut it created.
- Logs: `journalctl --user -u videosearch`.
- The Start shortcut below still works: it finds the service already up and just opens the page. With autostart, the browser bookmark or the installed web app (Edge/Chrome "Install this site as an app") is enough.

## Contributing / repo hygiene
This is a public repo. Secrets and personal or machine-specific details are never committed.

1. Install [gitleaks](https://github.com/gitleaks/gitleaks#installing).
2. Enable the pre-commit hook: `git config core.hooksPath scripts/hooks`. It also requires `user.email` to be your GitHub noreply address.
3. Optional: copy `.gitleaks.local.example.toml` to `.gitleaks.local.toml` and list your own usernames, hostnames, etc. The hook then blocks them too.
4. Copy `config.example.toml` to `config.toml` for local settings. It is git-ignored.
