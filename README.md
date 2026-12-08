# video-search

A local video semantic search and embedding project. Videos are split into clips, and each clip's frames, a generated visual caption, speech transcript (with an English translation of non-English speech), on-screen text and short audio notes are embedded together into one vector. Natural-language queries return ranked videos with the matching time range. Everything runs on one machine: no cloud APIs and no language model at query time. Further signals help rank the results: each clip's main subjects, short who-does-what phrases, and recognised names (characters, well-known people, games, shows, brands, logos). You can also attach your own tags and notes to a video, or confirm a result as the one you wanted. A small web page (served locally, used from the Windows browser) handles search, ingest and library maintenance.

Features:
- Search by describing what happens in a video; put an exact phrase in quotes to also match words (names, handles, quoted lines).
- Speech-to-text with language detection, English translation of non-English speech, OCR in many scripts, visual captions, main-subject lists, sound tags and speech-rate notes.
- Who-does-what phrases per clip ("dog running", "cat singing along to music") and recognised names: an image tagger for drawn characters and a vision-language model for characters, people, games, shows, brands and logos.
- Your own tags and free-text notes on any video (found by meaning as well as words), and a check to confirm "this is the video I wanted" for a search.
- An evaluation command that measures search quality on your own labelled queries.
- Resumable batch ingest with a file limit or a stop time; an upgrade command that redoes only the stages that changed.
- Exact-duplicate and possible-duplicate (re-encoded or resized copy) detection.
- Rescan that follows files you move or rename in Explorer.
- Automatic grouping of library videos into subfolders.
- Open a result in the default player, in VLC at the matched time, or in Explorer.
- Installable as a browser app, with optional start-at-login.

Design: [`spec/architecture.md`](spec/architecture.md). Open work: [`spec/deferred.md`](spec/deferred.md).

## Installation

### Requirements
- Windows 11 with WSL2 and a Linux distribution (the engine runs in WSL; the page is used from the Windows browser). Plain Linux also works for the engine, but the Windows integration (opening files, shortcuts, autostart) needs WSL2.
- An NVIDIA GPU with a recent driver (CUDA in WSL) and a budget of about 16 GB of VRAM. The models run one at a time; no separate CUDA toolkit is needed.
- Python 3.12, [uv](https://docs.astral.sh/uv/) and FFmpeg (installed in WSL, for example from the distribution's package manager).
- Optional: VLC on Windows, used for "Open at time".

### Steps
1. Clone the repository inside WSL (on the Linux filesystem, not under `/mnt/c`).
2. `uv sync` creates `.venv` with Python 3.12 and the pinned CUDA 12 build of PyTorch.
3. Copy `config.example.toml` to `config.toml` (git-ignored) and edit it. Set `[folders] inbox` and `library` to folders on the Windows drive as seen from WSL (for example `/mnt/c/Users/<you>/Videos/inbox`). The data folder (database, thumbnails, logs) defaults to `./data`. Other sections hold the service port, the search cutoff, duplicate and grouping settings, and the VLC path; the defaults are documented in the file.
4. `uv run videosearch init` creates the folders and the database. (Or activate `.venv` and run `videosearch ...` directly; the examples below assume that.)

The command-line option `-c CONFIG` (before the subcommand) selects another config file; otherwise `$VIDEOSEARCH_CONFIG`, then `./config.toml` is used.

Models download on first use: about 10 GB in total (embedding model, captioner, speech model and the sound tagger), plus about 18 GB for the two names models (the tagger and the larger vision-language model, which is downloaded in full and quantised to 4-bit on load), plus about 3 GB for the larger Whisper model, which is fetched only when a batch contains non-English speech. OCR models are small ONNX files fetched when first needed; per-script models (Cyrillic, Arabic, Korean, ...) download only when a video needs them.

### Start the service from Windows (optional)

**Start shortcut.** `videosearch shortcut [--out DIR] [--start-menu] [--desktop] [--distro NAME] [--project DIR]` generates a Windows `.bat` from the current environment and prints where it wrote it. By default it goes into the data folder; `--start-menu` and `--desktop` also write `Video search.bat` into those Windows folders so you can double-click or pin it. The `.bat` opens the page if the service already answers; otherwise it starts the service in a minimised console window (closing that window stops the service and lets WSL shut down), waits up to 60 seconds, and opens the page. It needs `curl.exe`, which ships with Windows 10 and 11. Generated files hold machine-specific values and are never committed. To edit one by hand, copy `scripts/windows/videosearch-start.example.bat` and fill in `<distro>`, `<project>` and `<config>`.

**Autostart.** Starts the web service when Windows starts, with nothing to click. WSL does not boot by itself, and systemd services do not keep a WSL instance alive, so there are two parts.

`videosearch autostart install [--config PATH] [--wsl-at-login]`
- Always: writes a systemd user unit (`~/.config/systemd/user/videosearch.service`, running `videosearch serve` with `Restart=on-failure`), enables it, and turns on user lingering (`loginctl enable-linger`) so it starts when WSL boots without a login session. If lingering is refused the command stops and tells you what to run.
- With `--wsl-at-login`: creates the Startup shortcut "Start WSL" (target `conhost.exe`, arguments `--headless wsl.exe -d "<distro>" --exec sleep infinity`; no window, no admin rights) and starts it once, so you need not log out. It is generic (not specific to this project) and is only created if no Startup shortcut keeping the distro running exists. **To make it by hand instead:** press Win+R, run `shell:startup`, choose New > Shortcut, paste `conhost.exe --headless wsl.exe -d <distro> --exec sleep infinity` (use your distribution's name), and name it "Start WSL".

Only the web service starts: no ingest and no model is loaded until the first search. Other commands: `videosearch autostart status` (unit, lingering, service, Startup shortcut and keep-alive), `videosearch autostart remove` (removes the unit; lingering and the shortcut stay, and its path is printed) and `remove --include-wsl-startup` (also stops the keep-alive and deletes the shortcut this command created). Service logs: `journalctl --user -u videosearch`. With autostart, a browser bookmark or the installed app is enough to open the page.

### Contributors
This is a public repository: secrets and personal or machine-specific details are never committed.
1. Install [gitleaks](https://github.com/gitleaks/gitleaks#installing).
2. Enable the pre-commit hook: `git config core.hooksPath scripts/hooks`. It also requires `user.email` to be your GitHub noreply address.
3. Optional: copy `.gitleaks.local.example.toml` to `.gitleaks.local.toml` and list your own usernames, hostnames and similar strings. The hook then blocks them too.
4. Run the tests with `uv run pytest -q`.

## Usage

### 1. Ingest videos
Put video files (mp4, mkv, webm, mov, avi, m4v, wmv, gif) in the inbox folder. A file is picked up once it has not changed for `stable_seconds` (default 2 minutes), so copies in progress are skipped. Then either:
- open the **Ingest** tab and click **Ingest now** (optionally with a file limit and a stop time), or
- run `videosearch ingest [--limit N] [--until HH:MM] [-v]` in WSL.

`--limit` caps the number of files for the run (default from `[ingest] default_limit`; 0 means no limit). `--until HH:MM` stops at the next occurrence of that local time, after the file in progress. Ctrl-C (or the page's Stop button) also stops after the current file; press Ctrl-C twice to abort at once. A stopped or interrupted run resumes where it stopped on the next run. A large first import is simply a series of runs.

Finished files move to the library folder (into `_unsorted` first, then into automatic group folders). Exact duplicates are recorded and moved to the library too. A file that fails moves to `<inbox>/_failed/` with a `.log` next to it; put it back in the inbox to retry. `videosearch status` shows inbox and index counts.

Only one job runs at a time; a command-line run and a page-started run cannot overlap (the second reports that another job is running).

### 2. Open the page
Start the service (`videosearch serve`, the Start shortcut, or autostart) and open <http://localhost:8700> (the port is `[search] port`). Edge and Chrome can install it as an app ("Install this site as an app"); the service must be running for the app to work.

### 3. Search
Type a description of what happens in the video, for example "a person riding a bicycle through a city", and press Enter.
- **Describe, do not keyword-match.** The default search compares the meaning of your query with each clip. Natural sentences work best.
- **Quote exact words.** A `"quoted phrase"` also searches the transcript, on-screen text, caption and file name, which suits names, handles and quoted lines.
- **Weak matches are hidden** by a relevance cutoff; when nothing passes, the page says "No good matches". "Show weaker matches" turns the cutoff off.
- The language filter keeps videos whose speech or on-screen text language matches.
- Each result has Open (default player), Open at m:ss (VLC), Show in Explorer, Copy path and ✎ Add text. Hover a thumbnail for a muted preview from the matched time; click it for sound (at 40% volume) and controls.
- **Score and "found by".** Each card shows a score from 0 to 100, relative to the top result (hover it for each signal's share), and a line naming what found the video: picture match, words, subject, action, name, your tags, your notes or your confirmation.
- **Chips** under the caption show the clip's main subjects, its actions, its recognised names and your tags.

#### Teach search about a video
When a search misses a video, or you know something no model can see (a song title, a nickname, where it came from):
- **✎ Add text** on a result card (or a Manage tab card) opens an editor with **Tags** (comma-separated phrases) and **Notes** (free text, up to 1000 characters, in your own words). Save or Ctrl+Enter stores them and the card updates at once.
  - A tag matches when all its words appear in the query ("cat singing song title" finds a video tagged "song title"); one shared word of a longer tag is a weaker match.
  - Notes are matched by meaning and by words: a search worded differently from the note still finds it. A single shared word ("cat") is not enough, so one-word searches do not pull up every noted video.
  - Command line: `videosearch tags <video id or file name> [--set "a, b"] [--add x] [--remove x]` and `videosearch notes <video id or file name> [--set "text" | --clear]` (no option prints them).
- **✓ Confirm a result** ("this is the video I wanted"): remembers the current search for that video. The same search, or a close paraphrase, then puts that video first, showing the clip you confirmed; click again to undo. Hover the button to see the saved searches. Command line: `videosearch confirmed <video id or file name> [--remove "query"]`.

Tags, notes and confirmations are kept with the video's data and survive re-ingest and a database rebuild.

On the command line: `videosearch search "query" [-n 20] [--lang xx] [--all] [--cpu] [--json]`.

### 4. Manage tab
- **Possible duplicates:** re-encoded, resized or lightly edited copies of a video. Each pair shows both files; "Not a duplicate" dismisses it for good. Nothing is hidden from search and no file is touched.
- **Exact duplicates:** each original with its copies.
- **Deleted:** videos the last rescan did not find. "Forget" (or "Forget all") removes them from the index; video files are never touched.
- **Failed to ingest:** files in the inbox's `_failed` folder with the stage, time and reason each failed. Fix the cause, then move the file back into the inbox to retry.
- **Recent group moves:** what automatic grouping moved.

### 5. Maintenance commands
Each is also a button on the Ingest tab.
- **Rescan** after moving, renaming or deleting library files in Explorer: `videosearch rescan [-v]`. It matches files by content, updates the database, marks files it cannot find as missing (hidden but kept, restored if you put the file back) and lists library files nothing points to. It never moves, renames or deletes a video. It does not ingest; move unindexed files to the inbox.
- **Forget lost videos:** `videosearch forget-missing [--yes]`.
- **Upgrade** after the pipeline changed (a newer version of this project): `videosearch upgrade [--limit N] [--until HH:MM] [-v]` redoes only the out-of-date stages (translate, audio, caption, subjects, actions, characters, names, embed) on library files. `videosearch status` shows how many files are out of date. Single stages: `videosearch translate`, `audio`, `caption`, `subjects`, `actions`, `names` and `embed` (each with `[--limit N] [--until HH:MM] [-v]`).
- **Actions** ("dog running", "woman singing"): the `actions` stage asks the captioner for short who-does-what phrases and whether anyone sings or talks, and search matches them by verb (sing, sings, sang) and subject. Add them to an existing library with `videosearch actions [--limit N] [--until HH:MM] [-v]` (or `upgrade`); result cards show them as small chips.
- **Names** (specific characters, well-known people, games, shows, brands, logos): two stages find them. `characters` runs an image tagger (about 1 GB of VRAM) and keeps confident character tags; search uses them only on clips whose caption describes drawn, animated or game footage, since the tagger can mistake a real person in a similar outfit for a character. `names` asks a 4-bit vision-language model (about 7 GB of VRAM) to name what it is sure of. Search matches the words of a name in any order ("quux zorblat" finds "zorblat quux"). Add them to an existing library with `videosearch names [--limit N] [--until HH:MM] [-v]` (or `upgrade`); result cards show them as chips.
- **Possible duplicates:** `videosearch neardup [--all] [-v]`. It runs by itself after an ingest or upgrade that embedded something; `--all` compares every video again.
- **Regroup:** `videosearch regroup [--dry-run] [-v]` sorts library videos into one level of subfolders by their main subject ("cat", "minecraft"; near-duplicates stay together), so "Show in Explorer" lands in a small folder. It is fully automatic and also runs after an ingest, an upgrade and a rescan that found moved files. A video you move into a group folder yourself stays there; moving it back to `_unsorted` or the library folder hands it back to the program. Set `[groups] enabled = false` to turn it off.

### 6. Evaluate search quality
`videosearch eval QUERIES.txt [--variants NAME ...] [--json PATH] [--cpu]` runs a file of queries with known answers and prints Recall@1/5/10 and MRR overall and per query type. Each line is `query | expected file-name part`; see `eval/queries.example.txt` for the format. Keep your own file in `local/` (git-ignored). Write descriptive queries from what you see in the videos rather than from their captions, include the names, text and phrases you really search for, and re-run the file after any change to the search or the pipeline: an added signal can lower accuracy on ordinary searches while it fixes others.

## More
- [`spec/architecture.md`](spec/architecture.md): how the pipeline, index, search, service and page work.
- [`spec/deferred.md`](spec/deferred.md): work not done, values still to tune, known limits.
- [`spec/archive/build-plan.md`](spec/archive/build-plan.md): the original plan and measurement log (history).
