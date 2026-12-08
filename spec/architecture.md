# Architecture

How the code works today. Setup is in [`docs/setup.md`](../docs/setup.md) and usage in the [README](../README.md); work that is not done is in [`deferred.md`](deferred.md); the original plan and its measurement log are archived in [`archive/build-plan.md`](archive/build-plan.md).

## 1. Purpose

A local video semantic search and embedding project. A library of videos (mostly short clips, seconds to a few minutes) is split into clips, each clip is described by several signals (frames, a visual caption, speech, an English translation of non-English speech, on-screen text, short audio notes) and embedded into one vector. Natural-language queries return ranked videos with the matched time range.

Constraints that shape the design:
- Everything runs on one machine. No cloud APIs, and no language model at query time (a query costs one embedding).
- Models must have licences that allow commercial use (Apache-2.0, MIT, BSD).
- The engine runs under WSL2/Linux with CUDA. Videos stay on the Windows side; the index lives on the Linux filesystem (SQLite is not kept on `/mnt/c`).
- No custom Windows application: a browser page and an optional `.bat` shortcut.
- Video files are never deleted or overwritten. Files are moved only by ingest (inbox to library) and by automatic grouping (inside the library folder).

## 2. Folders and data

| Folder | Config key | Contents |
|---|---|---|
| Inbox | `[folders] inbox` | New files wait here. Only files directly in the inbox are ingested. |
| Library | `[folders] library` | Processed files. One level of group subfolders, plus the unsorted folder. |
| `<library>/_unsorted` | `[groups] unsorted_folder` | Where a finished ingest lands first (when grouping is enabled). With grouping off, files go to the library folder itself. |
| `<inbox>/_failed` | fixed | Files whose processing failed, with a `.log` next to each. |
| Data | `[folders] data` (default `./data`) | The index and everything derived. Git-ignored. |

Group subfolders are created, named and filled by the program (section 11). The folder is the group: a video's group is the first folder under the library folder.

The data folder holds:

```
data/
  library.db                 SQLite index (WAL mode)
  job.lock                   one-job-at-a-time lock (section 3.4)
  logs/ingest.log            debug log of every command
  sidecars/<sha256>/         one folder per distinct file content
    probe.json               ffprobe output
    transcript.json          Whisper segments, word timestamps, language, discarded text
    clips.json               clip boundaries, method (whole | shots | fixed), shot cuts
    translation.json         English text of non-English speech (segments and per clip)
    ocr.json                 per keyframe OCR boxes, scripts found, text language
    audio.json               per clip: language, speech rate, loudness, sound tags, notes line
    captions.json            visual caption per clip, prompt, uncleaned model text
    subjects.json            main subjects per clip (canonical), prompt, raw model replies
    actions.json             per clip: raw actions and mouth replies, parsed phrases with their canonical subjects, mouth {yes, who}, derived notes, final list; prompts
    characters.json          per clip: every character tag at or above 0.5 with its best probability and frame count, the kept tags (best probability at least 0.85) and the search names made from them
    names.json               per clip: the raw names reply and the parsed names; model, prompt
    tags.json                the user's manual tags for the video (written by the tags API and CLI, not a stage)
    notes.json               the user's free-text notes for the video (text only, no vectors; written by the notes API and CLI, not a stage)
    confirmed.json           the queries the user confirmed for the video (query text, clip index, time; written by the confirm API and CLI, not a stage)
    embed.npy                float16 vectors, one row per clip index
    embed.json               model, revision, settings, frames used per clip
    thumbs/<clip_idx>.jpg    one thumbnail per clip
    exp/                     experiment outputs only (safe to delete)
```

The sidecars are the source of truth for what each stage produced. Because raw extractions are kept, a model or prompt change only needs the affected stages redone, and the vector table can be rebuilt from `embed.npy` without a GPU (`embed.rebuild_vectors`).

Supported file types (`inbox.VIDEO_EXTS`): mp4, mkv, webm, mov, avi, m4v, wmv, gif. Names starting with `.` or `~$` are ignored.

## 3. Ingest pipeline

Ingest is manual: the inbox is scanned only when a run starts (from the page, `videosearch ingest`, or `POST /api/ingest`). There is no folder watching and no background scan.

### 3.1 Run flow

`ingest.Ingest.run` works stage by stage over a whole batch, so each model loads once per batch and is freed afterwards.

1. **Scan.** `inbox.scan_inbox` splits video files into *ready* (modified time at least `[ingest] stable_seconds` ago) and *waiting* (probably still copying). A Windows copy keeps the modified time at "now" while writing, so finished copies are ready at once and downloads wait.
2. **Limit.** Up to `--limit` files (default `[ingest] default_limit`; 0 means no limit) are taken in name order; the rest are counted as left for the next run.
3. **Register.** Each file is hashed (sha256) and checked again for changes. The hash decides what happens:
   - new content: a `videos` row with status `processing`;
   - same content as an indexed original in the library: recorded as an **exact duplicate** (`status='duplicate'`, `duplicate_of` points at the original); the file moves to the library and is not processed;
   - an original flagged `missing` whose file just reappeared in the inbox: the record is restored and the file moves back into the library, no re-ingest;
   - a file already `processing` (same path, or renamed while the old path is gone): resumed;
   - a previously failed file put back: stage markers cleared, retried from scratch.
4. **Stages** (below), each over the whole batch.
5. **Finish.** A video with every stage done moves to the library (the unsorted folder, with grouping on) and becomes `done` with the current `pipeline_version`. A video where a stage raised moves to `_failed` with a `.log` (stage, time, traceback) and becomes `failed`; its other batch files go on. Name collisions get a numeric suffix (`name (2).mp4`). Nothing is ever overwritten.
6. **After the run**, if anything finished: possible-duplicate detection and automatic regrouping (section 11) run, each guarded so a failure there cannot fail the ingest.

### 3.2 Stages, in order

Every stage is required for a new file and recorded in `video_stages(video_id, stage, version)`. All stage versions together are hashed into `videos.pipeline_version`.

| # | Stage (version) | Produces | Notes |
|---|---|---|---|
| 1 | `probe` (1) | `probe.json`, duration, fps, size, codecs on `videos` | ffprobe. |
| 2 | `transcribe` (1) | `transcript.json`, `videos.speech_lang` and its probability | faster-whisper `large-v3-turbo`, 16 kHz mono audio, word timestamps, no VAD. A hallucination guard discards the transcript and stores the language as "unknown" when the language probability is below 0.5 or every segment is a known stock phrase ("Thank you."). Files without an audio stream get an empty result. |
| 3 | `segment` (2) | `clips.json`, `clips` rows with the transcript words of each clip | Section 4. Runs after transcription because long files are split at sentence ends. |
| 4 | `translate` (1) | `translation.json`, `clips.translation` | Whisper `large-v3` with the `translate` task, only for videos whose spoken language is known and not English and that have a transcript; others get an empty result and never load the model. Language is forced to the detected one; stock-phrase segments are dropped; each segment goes to the clip holding its midpoint. Needs `transcribe`, `segment`. |
| 5 | `ocr` (2) | `ocr.json`, `clips.ocr_text`, `videos.text_lang` | 2 to 4 keyframes per clip (one per 12 s), RapidOCR with PP-OCRv6 small models on the CPU. A frame identical to the previous one reuses its result. Boxes that read as unsure are re-read with per-script models (Cyrillic, Arabic, Korean, Devanagari, Thai, Greek, ...); the replacement is kept only if mostly letters of that script and clearly higher scoring. Text language comes from lingua on the deduplicated text after removing handles, URLs and platform names, stored only above a length and confidence floor, else "unknown". |
| 6 | `thumbs` (1) | `thumbs/<idx>.jpg`, `clips.thumb_path` | Middle frame, long side at most 480 px, made at ingest so results load at once. |
| 7 | `audio` (3) | `audio.json` | Audio notes per clip (below). Needs `probe`, `transcribe`, `segment`. |
| 8 | `caption` (3) | `captions.json`, `clips.caption` | The larger vision-language model of the `names` stage (`Qwen/Qwen3-VL-8B-Instruct`, 4-bit, model group `namer`), 8 evenly spaced frames per clip (long side 640) shown as separate images in time order, greedy, up to 160 new tokens. The prompt says the images are frames of one clip in time order and asks for 2-3 sentences in the order things happen ("first ..., then ..."): the people, animals or characters, what they do, the setting, the type of footage, what is playing on any screen or TV in view, any sudden event, and a brief quote of meaningful on-screen text (no handles, usernames or watermarks). The model sees frames only, never the transcript or audio notes; a sentence naming its inputs is dropped. Needs only `segment`. Version 2 used the 2B model on video input with a shorter prompt. Measured on the labelled query set (see "Labelled set on a real library"): same Recall@1 as the 2B caption, fewer wrong videos shown per search (6.1 down to 5.1), about 3.7 s per clip. `names` follows directly so one load of the 8B model serves both stages. |
| 9 | `names` (1) | `names.json`, `clips.names` | `Qwen/Qwen3-VL-8B-Instruct` in 4-bit (bitsandbytes NF4, bf16 compute, about 7 GB of VRAM; model group `namer`, shared with `caption`: the loaded model is reused when the two stages run one after the other). Three evenly spaced still frames per clip (long side 1024) are given as separate images (video input recognised fewer names), greedy decoding, up to 60 new tokens, one prompt: name any specific, recognisable characters, real people, games, shows, films, anime, brands or logos using proper names, only when sure, otherwise `none`, comma-separated (the prompt's examples are invented names). `names.parse_reply` splits on commas, strips quotes and periods, drops `none`, hashtags, `@` mentions, URLs and handle-like single tokens, splits "X from Y" into two entries, lower-cases, drops entries over 6 words, removes duplicates (the model sometimes loops) and keeps 12. The sidecar keeps the model id, the prompt, the raw reply and the parsed names per clip. Importing `names.py` sets `USE_HUB_KERNELS=NO` before transformers is imported, because the downloaded kernel transformers would otherwise swap in needs a C compiler and crashes at generate time. Needs `segment`. Not part of the embedding text. On-screen text is not handled here: the OCR stage already covers it. |
| 10 | `subjects` (1) | `subjects.json`, `clips.subjects` | The 2B captioner (`Qwen/Qwen3-VL-2B-Instruct`, bf16, video input of 8 evenly spaced frames per clip, long side 768; model group `captioner`), right after `names`. A short imperative prompt asks for at most 5 comma-separated plain common nouns (1 to 3 words), most prominent first: animals, kinds of people, characters, main objects, vehicles, and the kind of footage when it is a recognisable thing ("minecraft", "video game"); no mood, style, colour or camera words, no rooms or furniture. Greedy, up to 30 new tokens. `subjects.normalize_subjects` cleans the reply: lower case, no numbering or articles, singular, a small synonym map (kitten, tabby -> cat; puppy -> dog; guy -> man; kids -> child), duplicates and vague or over-long items dropped. Stored comma-separated in order. Not part of the embedding text, so redoing it redoes nothing else. Needs only `segment`. |
| 11 | `actions` (1) | `actions.json`, `clips.actions`, `clips.mouth` | The 2B captioner and the same 8 frames per clip (decoded once for both prompts), right after `subjects` (one model load serves both stages). Two prompts. **Actions:** up to 5 short subject + verb phrases, comma-separated ("dog running, woman singing"), up to 50 new tokens; the prompt has no mouth example, which would make the model say it for almost every animal clip. `actions.normalize_actions` lower-cases, strips quotes, periods and numbering, drops empty, duplicate and over-6-word phrases (and one-word items) and keeps 5. **Mouth:** a separate yes/no question ("is any person or animal singing, talking, or moving its mouth as if speaking? If yes, say who"), up to 25 new tokens, read by `actions.parse_mouth` into yes/no plus who as a canonical noun ("the person in the video" -> person, "the kittens" -> cat). **Derived note:** when the mouth moves and no phrase already says talking, speaking or singing: with a kept transcript the list gets "<who> talking"; with no transcript and music in the clip's audio notes or tags (`audio.json`) it gets "<who> singing along to music" (who defaults to "someone"). The text is stored as written ("kitten playing" stays); the canonical subject is worked out when needed. `clips.actions` holds the final phrases joined by ", "; `clips.mouth` is NULL (no reply), 0 or 1. Not part of the embedding text and not in the keyword indexes. Needs `transcribe`, `segment` and `audio` (the derived note uses the transcript and audio notes), so redoing any of them redoes it. |
| 12 | `characters` (1) | `characters.json`, `clips.characters` | An anime-style image tagger (`SmilingWolf/wd-eva02-large-tagger-v3`, timm, float16, about 1 GB of VRAM) in its own model group (`tagger`). 8 evenly spaced frames per clip (long side 768) are padded to a white square, transformed to the model's input and swapped to BGR, then scored in one batch; the per-tag maximum over the frames is taken and only character tags (category 4 of `selected_tags.csv`) are used. A tag is **kept** when its best frame reaches 0.85 (`names.CHARACTER_MIN`); the sidecar also stores every character tag at 0.5 or more with its best probability and the number of frames at or above 0.5, so the threshold can be retuned without a rerun. `names.normalize_tag` makes search names: underscores to spaces, lower case, escaped parentheses unescaped, and a trailing parenthesised qualifier (a series) becomes its own entry (`zorblat_(quux_quest)` gives `zorblat` and `quux quest`); no duplicates. `clips.characters` holds the entries joined by ", " (empty string: ran, found nothing; NULL: not run). Needs `segment`. Not part of the embedding text and not in the keyword indexes. |
| 13 | `embed` (`2-<settings hash>`) | `embed.npy`, `embed.json`, `clip_vec` rows, `meta` entries | Section 5. Needs every stage above except `thumbs`. |

**Audio notes** (`audio.py`) turn cheap measurements into plain words: the spoken language name; speech rate from the Whisper word timestamps (slow / normal / fast / very fast, with per-language-family bands; no label for little speech); integrated loudness from ffmpeg `ebur128` (quiet / normal / loud); an "excited" flag from shout-like tags or loud/fast speech with a high momentary peak; "singing in <Language>" when the tagger hears sung vocals; and sound tags from an AudioSet tagger (AST, run on windows of up to 10 s) mapped from a curated label subset to plain words, with a higher threshold for alarm-like and one-off sounds. Example line: `fast, excited speech in <Language>; loud; laughter`. Normal rate or loudness is left out.

### 3.3 Versions, dependencies and resumability

- Each stage has a `version` string. A stage counts as done for a video only when `video_stages` holds that stage at its **current** version.
- A stage declares `needs`, the earlier stages whose output it builds on (`None` means every earlier stage). When a stage is redone, the markers of the later stages that need it are deleted, so they are redone too. Examples: a new translation, caption or audio version redoes `embed` and nothing else; `caption` needs only `segment`, so it never waits for audio or speech.
- Each stage runs for one video inside one SQLite transaction together with its marker, so an interrupted run never leaves half-written state in the database. The next run continues from the markers; an interrupted file simply restarts its current stage.
- `embed`'s version includes a hash of the model, preprocessing and text-format settings, so changing them marks every embedding out of date.
- The stages that changed after files were already in the library (`translate`, `audio`, `caption`, `names`, `subjects`, `actions`, `characters`, `embed`) are **back-fillable**: they can be run on library files where they are missing or old. `videosearch upgrade` runs all out-of-date back-fillable stages in pipeline order (translate, audio, caption, names, subjects, actions, characters, embed) over the first N out-of-date files, loading each model once (`caption` and `names` share the 8B model, `subjects` and `actions` the 2B one). A file where a stage fails skips its later stages and is retried on the next upgrade. The single-stage commands (`translate`, `audio`, `caption`, `subjects`, `actions`, `embed`) redo one stage (`videosearch names` back-fills `characters` and then `names`, each loading its own model); an existing library gets subjects with `videosearch upgrade` or `videosearch subjects`, actions with `videosearch upgrade` or `videosearch actions`, and recognised names with `videosearch upgrade` or `videosearch names`. Missing files (flagged by rescan) and duplicate records are skipped. `status` and `/api/status` report out-of-date counts per stage.
- After an upgrade or an `embed` back-fill that embedded something, possible-duplicate detection and regrouping run, as after an ingest.

### 3.4 Job lock, limits and stopping

- **Job lock.** One job at a time across processes: an `flock` on `<data>/job.lock` (`joblock.py`). The holder writes its kind and pid only for messages. The OS drops the lock if the holder dies. Every command that changes the index (`ingest`, `upgrade`, `translate`, `audio`, `caption`, `subjects`, `actions`, `names`, `embed`, `neardup`, `rescan`, `regroup`, `forget-missing`, `experiment ...`) and every service job takes it. A second one fails with exit code 3 on the command line and HTTP 409 on the API.
- **`--limit N`** caps the number of files in a run. **`--until HH:MM`** stops at the next occurrence of that local time. Both are checked before each file at each stage, so a run stops at the end of a file's current stage, not mid-file; a single very long file can therefore overrun the time by the length of one stage.
- **Stop.** The first Ctrl-C (or `POST /api/jobs/stop`) sets a stop flag with the same effect; a second Ctrl-C aborts at once. A stopped run leaves files that finished every stage moved to the library and the rest in the inbox with their markers; the job status is `stopped`. ffmpeg and ffprobe run in their own process group so a terminal Ctrl-C does not kill a decode and fail the file.
- **Job records.** Each ingest, back-fill and upgrade writes a `jobs` row (kind, times, status `running | done | stopped | failed`, counts as JSON, error).

## 4. Clip segmentation rules

`segment.py` (`plan_clips`, a pure function of duration, shot cuts and sentence ends):

- **A file up to 60 s (`WHOLE_FILE_MAX`) is one clip.** No shot detection.
- Longer files start from shots found by PySceneDetect's `AdaptiveDetector` (OpenCV backend, downscaled). If detection fails the file is split on time and transcript only (`method: fixed`).
- **Merge short pieces.** Adjacent shots shorter than 15 s (`MIN_CLIP`) are merged: the boundary on the side of the shorter neighbour is dropped, so the short piece joins it (the first piece joins the next, the last joins the previous). A fast-edited file therefore does not turn into many tiny clips.
- **Split long pieces.** A piece longer than 60 s (`MAX_CLIP`) is split at the transcript sentence end closest to 40 s from its start, searched in the 30 to 45 s window; with no sentence end there (including no transcript) it is split at 40 s. Repeat until every piece fits. Sentence ends are segment ends whose text ends in `. ? ! …` or the CJK equivalents; if no segment looks final, every segment end counts. Static videos with few cuts thus fall back to transcript-based splitting every 30 to 45 s.
- **Overlap.** Each inner boundary is moved 1 s (`OVERLAP`) into the neighbouring clip on both sides, so speech near a cut belongs to both clips.
- Transcript words are assigned to a clip when the word's midpoint falls inside it; OCR text and thumbnails are per clip.
- Very short clips sample frames faster for embedding, so there are at least 4 frames (section 5).

## 5. Embedding

`embed.py`, model Qwen3-VL-Embedding-2B (2048-d, bf16 on GPU, fp32 on CPU, SDPA attention). One vector per clip from its frames and text in a single pass, L2-normalised.

- **Frames.** Sampled by ffmpeg at 2 per second, at least 4 for very short clips, at most 32, never more than the source has, an even number (the model merges frame pairs), long side at most 768 px. The 8,192-token input cap binds before memory does (about 170 tokens per 768 px frame).
- **Composed text.** One line per part, empty parts left out:

  ```
  Description: <visual caption>
  Audio: <audio notes>
  Speech (<Language>): <transcript>
  Speech (English translation): <translation>
  On-screen text: <on-screen text>
  ```

  The speech line reads `Speech: ...` when the language is unknown. The translation line exists only when the clip has a transcript and a translation (non-English speech). The file name is not embedded; it is searched through the keyword index. The layout is versioned (`TEXT_FORMAT`) and hashed into the stage version.
- **Length.** The text is cut to 1,500 tokens; if the clip still exceeds the model input, it is retried with 300 tokens and then with no text.
- **Instructions.** Documents use `Represent the user's input.`; queries use `Retrieve videos relevant to the query.` Both are stored in `meta`.
- **Storage.** Vectors go to `embed.npy` (float16) and, as float32, to the sqlite-vec table `clip_vec`. `meta` records model, revision, dimension, instructions and settings.

## 6. The index (SQLite)

`db.py`; the file is opened with WAL, foreign keys on, sqlite-vec loaded. `PRAGMA user_version` holds the schema version and `MIGRATIONS` is an ordered list of SQL scripts, each applied in its own transaction on connect. A database newer than the program is refused. Current version: 12.

| Table | Purpose |
|---|---|
| `videos` | One row per file: `sha256`, unique `path` (current location), `orig_name` (name at arrival), size, mtime, duration, fps, resolution, codecs, `speech_lang(+prob)`, `speech_langs` (unused), `text_lang`, `status` (`pending | processing | done | failed | duplicate`), `duplicate_of`, `pipeline_version`, `error`, `missing` (file not found by the last rescan; index kept), `group_locked` (the user moved it into a group folder), `tags` (manual tags, see 7.1), `notes` (free text, see 7.3), timestamps. |
| `note_pieces` | The embedded pieces of a video's notes: `video_id` (the original; cascade), `idx`, `text`, `vec` (float32 query-embedder vector, `embed.DIMS` values, NULL until the searcher has embedded it); unique `(video_id, idx)`. See 7.3. |
| `confirmed_queries` | One row per confirmed query: `video_id` (the original; cascade), `clip_id` and `clip_idx` of the confirmed clip, `query`, `norm`, `vec` (float32 query embedding, `embed.DIMS` values, NULL until the searcher has embedded it), `created_at`; unique `(video_id, norm)`. See 7.2. |
| `clips` | One row per clip: `video_id`, `idx`, `start_s`, `end_s`, `transcript`, `translation`, `ocr_text`, `caption`, `subjects`, `actions` (phrases joined by ", "), `mouth` (NULL unknown, 0, 1), `names` and `characters` (entries joined by ", "; NULL = stage not run), `thumb_path`. |
| `video_stages` | Per-stage done markers `(video_id, stage, version)`. |
| `clips_fts` | FTS5 (`unicode61 remove_diacritics 2`) over transcript, OCR text, caption, subjects and file name; rowid is the clip id. |
| `clips_fts_tri` | The same columns with the `trigram` tokenizer, so CJK text without spaces and substrings are keyword-searchable. |
| `clip_vec` | sqlite-vec `vec0` table, one `float[2048]` per clip. |
| `near_duplicates` | Possible-duplicate pairs `(video_a < video_b, score, status flagged | dismissed, found_at)`, unique per pair. |
| `near_dup_checked` | Which embed run each video was last compared for (makes the check incremental). |
| `group_moves` | Log of moves made by automatic grouping: video, from and to folder, reason, time. |
| `jobs` | One row per ingest, back-fill or upgrade. |
| `meta` | Key-value: embedding model, revision, dimension, instructions, settings. |

There is no table for groups: the folder on disk is the group. Triggers keep both FTS tables in step with `clips` (insert, update of transcript/OCR/caption/subjects, delete) and with the file name (`videos.orig_name` update), and delete a clip's vector with the clip. The translation, the actions, the names and the characters are not in the FTS tables (the action and names retrievers read their columns directly, so the extra index and rebuild buy nothing). Migrations so far: core tables; keyword indexes and vectors; `clips.translation`; `videos.missing`; near-duplicate tables; `group_locked` and `group_moves`; `clips.subjects` (the FTS tables and triggers are rebuilt with a subjects column); `videos.tags`; `confirmed_queries`; `clips.actions` and `clips.mouth` (not in the FTS tables); `clips.names` and `clips.characters` (migration 11, not in the FTS tables).

## 7. Search

`search.Searcher` lives as long as the service. It holds all clip vectors of searchable videos in RAM (float16; `status='done'`, not a duplicate record, not missing) and loads the query embedder lazily on a chosen device (`cuda` or `cpu`); it can unload the model (the matrix stays) and unloads it after `idle_unload_minutes` without queries.

**Meaning first.** Most searches describe what happens in a video, so the default search uses the vector retriever alone, plus the always-on subject, tag, notes and confirmed retrievers (steps 4, 5, 5a and 6):
1. The query is embedded with the query instruction and compared with every clip vector (chunked matrix product, float32 maths), keeping the top 100.
2. **Keyword retriever** (`[search] keyword_mode`: `quoted` (default), `always`, `never`). In `quoted` mode it takes part only when the query contains a `"quoted phrase"` with at least one letter or digit. It runs FTS5 BM25 over `clips_fts` and, for terms of 3 or more characters, over `clips_fts_tri`, top 100 each; a clip's keyword rank is the better of its two ranks. The MATCH expression is built only from quoted tokens, so typed text never reaches FTS5 as syntax. Terms are OR-ed; common English function words are dropped when other terms remain; a quoted phrase stays a phrase.
3. **Keyword gate.** A keyword hit takes part only if the clip matches a quoted phrase, or covers enough distinct content terms (all of them for 1 or 2 terms, at least half, rounded up, for 3 or more). Coverage is counted per clip over both indexes and all text columns, but only over the top 100 BM25 hits per index.
4. **Subject retriever** (always on, independent of `keyword_mode`). The query's content words and two-word phrases of neighbouring content words are canonicalised with `subjects.canonical` ("kittens" -> "cat"; filler such as "video" and function words are skipped). Clips whose `clips.subjects` list holds one of the terms are ranked by the number of matched terms, then by the position of the matched subject in the clip's list (first subject strongest). A subject equals the term exactly, or is a longer phrase ending in it ("black cat" for "cat"); there is no substring match. Up to 2000 hits, language filter and visibility rules as for the other retrievers.
4a. **Action retriever** (always on, independent of `keyword_mode`; sits between the subject and tag retrievers in the numbering). Matches the clip's "who does what" phrases (`clips.actions`, the actions stage). The query's words (without function words and filler such as "video") are reduced to verb stems by `actions.stem`: a small irregular table (sang, ran, ate, held, took ...) plus suffix stripping of -ing, -s, -es, -ed, -ied, -ies with doubled consonants undone and a final e dropped, so sing, sings, singing, sang meet at one stem, as do run/running/ran, dance/dancing, hold/holding. A phrase's verb is its first word after the subject that looks like a verb (-ing, -ed, an irregular form; else its second word), and its subject is the words before it up to a preposition, canonicalised with `subjects.canonical` ("kitten playing" -> subject cat, verb play; "man in a hat talking" -> man, talk; a trailing "being" is dropped). A phrase **matches** when its verb stem is among the query stems; the match is **strong** when its subject also equals (or ends with: "black dog") a canonical query noun, the same terms the subject retriever uses. Clips rank strong matches first, then by the number of matched phrases, then by the position of the first matched phrase; up to 2000 hits, language filter and visibility rules as for the others. A weak match only adds its fusion score; only strong matches are exempt from the relevance cutoff. Results carry `ranks.action`, `actions` (the phrases of the best clip) and `timings_ms.action`.
4b. **Names retriever** (always on, independent of `keyword_mode`; `names.py`). Matches the clip's recognised names: the entries of `clips.names` (the vision model's reply) and `clips.characters` (the tagger), joined and deduplicated. The tagger's entries count only when the clip's current caption or subjects describe drawn, animated or game footage (`names.looks_drawn`: anime, animated, cartoon, game, gameplay, drawn, illustration, comic, manga, character, sprite as whole words): trained on drawn images, it names characters for real people in similar outfits. The check runs at search time, so a new caption takes effect without rerunning the tagger. The same rule applies to the `names` shown on result cards. Query and entries are split into lower-case words (as for tags). An entry is a **full** match when all its words occur as whole words in the query, in any order ("zorblat quux" matches "quux zorblat dancing"; a one-word entry equals a query word), and a **partial** match when a multi-word entry that is not a full match shares at least one word of 3 or more letters with the query that is not generic (`names.GENERIC`: the, from, logo, game, video, and, of, man, woman, character and similar) or a search stop word. An entry made only of generic words never matches. Clips rank full matches first, then more matched entries, then more matched query words, then more partial entries; up to 2000 hits, language filter and visibility rules as for the others. Rank is per clip (the best clip of a video then represents it). A partial match only adds its fusion score; only full matches are exempt from the relevance cutoff. Results carry `ranks.names`, `names` (the best clip's names, then its characters, no repeats) and `timings_ms.names`. The evaluation harness names its retrievers explicitly, so its variants leave `names` off.
5. **Tag retriever** (always on). Manual tags (7.1) are words a user typed onto a video because no model can see or hear them. Query and tags are lower-cased and split into words. A tag matches fully when its words occur as a whole-word sequence in the query (a one-word tag equals a query word; "song title" is found in "cat singing song title"). A multi-word tag also matches partially when a query word (not a stop word) equals one of its words, but only when that word is rare in the library: in at most 3% of clips (`RARE_MAX_SHARE`) or at most 2 clips (`RARE_MIN_CLIPS`), counted in the word index (`Searcher._common_words`). Without that rule a tag such as "my man" put its video first for every search containing "man"; on the labelled set, five real tags had cut Recall@1 from 82% to 75%, and with the rule tags cost nothing there while every tagged video is still first for its own tag words. Videos are ranked by full matches first, then by the number of query words matched; every clip of a matching video gets the video's rank (the other retrievers still choose the best clip). Same visibility and language rules as the other retrievers; the rank is reported as `ranks.tag` and the step in `timings_ms.tag`.
5a. **Notes retriever** (always on). Free-text notes (7.3). By meaning: the cosine of the search's query vector (`Searcher.query_vector`) with each piece vector of the video's notes; the best one is the video's meaning score, a hit when it is at least `notes.MIN_SIM` (0.62, provisional: on sample notes, paraphrasing searches scored 0.59-0.89, unrelated ones up to 0.48 and a bare one-word search for something the note mentions up to 0.58; `Searcher.note_similarities(query, video_id)` returns the per-piece cosines for recalibration). Missing piece vectors are embedded with the query-side call and saved on the way. By words: a full hit when every non-stop word of the query is a whole word of the note, a partial hit when at least half of them are; either needs at least two shared words (`notes.MIN_WORD_HITS`), since a single shared word ("cat") would put every note mentioning it first. One-word searches count only by meaning, and the meaning threshold sits above what a bare word scores. Full word hits and meaning hits rank first, ordered by (full word, cosine), then partial hits; each video gets one rank, shared by all its clips. Reported as `ranks.notes` and `timings_ms.notes`. The eval variants name their retrievers and leave it off.
6. **Confirmed retriever** (always on). Queries the user confirmed with "this is the video I wanted" (7.2). A stored query matches when its normal form (lower case, whitespace collapsed) equals the search's (exact) or the cosine of the two query vectors is at least `confirmed.MIN_SIM` (0.88). Exact matches rank first, then by cosine; each video gets one rank, and only its confirmed clip carries it, so the card shows that clip (if the clip is gone it is found again by its index, else every clip of the video gets the rank). The rank is reported as `ranks.confirmed`, the step in `timings_ms.confirmed`. Every result also carries `confirmed` (true when the video is confirmed for exactly this query) and `confirmed_queries` (its saved query texts). The eval variants name their retrievers and leave it off.
7. **Fusion.** Reciprocal rank fusion with k = 60 and weights vector 1.0, keyword 0.5 (`[search] keyword_weight`), subject 0.2, action 0.1, names 0.4, tag 1.5, notes 1.5, confirmed 2.0 (`DEFAULT_WEIGHTS`, not configurable; a tag hit beats a plain vector hit and a confirmed hit beats a tag hit). Subjects, actions and names are tie-breakers: measured on a labelled query set of a real library, at 0.8 / 0.8 / 1.2 they promoted every clip sharing a common word ("cat", "man holding") above the best visual match and cut Recall@1 on descriptive queries from 78% to 59%; at 0.2 / 0.1 / 0.4 it is 74% while a query only they answer well (a clip whose action phrase matches) still ranks first. Without hits from any other retriever the order is the vector order.
8. **Relevance cutoff.** Raw cosine similarity is kept per clip. A clip without a keyword, strong action, full names, tag, strong notes (meaning or full word hit; a partial one is not exempt) or confirmed hit is dropped when its cosine is below `min_similarity` (0.30) or more than `similarity_margin` (0.12) below the best cosine for the query. A query matching nothing therefore returns nothing. A subject hit is not exempt: with it, any query containing a common subject ("cat") showed every clip of it, more than doubling the wrong videos shown per query. `all_matches` (`--all`, `all=1`, "Show weaker matches") switches the cutoff off. The number of dropped clips is returned as `hidden`.
9. **Optional rerank hook.** `Searcher.reranker` can reorder the fused rows; it is off and nothing is wired to it.
10. **Group by video.** The best clip gives the video its rank; up to 10 other matching clips are attached as "more matches" (`more_total` counts all). A language filter (speech or on-screen text language) applies before truncation.
11. **Duplicates.** A duplicate record never appears; its original does, with `has_duplicates` and the copies' paths. Videos flagged as possible duplicates carry those pairs too.
12. **Snippets.** With a keyword hit: FTS5 `snippet()` with the matched terms wrapped in `«»` (the page escapes the text before highlighting). Otherwise the first about 200 characters of the clip's caption, transcript or on-screen text.

### 7.1 Manual tags

`tags.py`. A video has an ordered list of short phrases, normalised as trimmed, lower case, inner whitespace collapsed, commas separating tags, empty and repeated tags dropped (at most 50 tags of 80 characters). They are stored in `videos.tags` (joined by ", ") on the original's record and mirrored to `tags.json` in the video's sidecar folder; no pipeline stage reads or writes either, so re-running stages, rescans, moves (by hand or by grouping) and promoting a copy keep them. When a video is registered and its record is new (for example after the database was rebuilt) while `tags.json` exists, the tags are restored from it. A duplicate record reads and writes its original's tags. Forgetting a lost video deletes its sidecar folder, tags included.

### 7.3 Manual notes

`notes.py`. A video has one free-text note (at most 1000 characters; whitespace trimmed and collapsed, line breaks kept as single newlines). It is stored in `videos.notes` on the original's record and mirrored to `notes.json` (text only) in the sidecar folder; like tags, no pipeline stage touches it, a record created for known content gets it back from the sidecar, and a duplicate record reads and writes its original's. For the meaning match the note is cut into pieces stored in `note_pieces`: sentences (. ! ?), lines and semicolon parts, fragments under 3 words merged into a neighbour, pieces over 30 words cut at word boundaries, plus the whole note as one more piece when it is at most 60 words; at most 20 pieces. Piece vectors start empty (also after a restore) and are filled by the next search; an edit keeps the vectors of unchanged pieces.

### 7.2 Confirmed queries

`confirmed.py`. Each result card has a check button ("This is the video I wanted"). Clicking it saves the current query as confirmed for that video, together with the clip shown on the card; clicking again removes it, and the button starts out on when the video is confirmed for exactly the query shown. The page flips the button without re-running the search; its tooltip lists the video's saved queries. API: `POST /api/videos/{id}/confirm` `{"query", "clip_id"}`, `DELETE /api/videos/{id}/confirm` (`{"query"}` as JSON or `?query=`), `GET /api/videos/{id}/confirmed`; CLI: `videosearch confirmed <video id or file name> [--remove "query"]`.

A confirmation belongs to the original's record (a duplicate record reads and writes its original's); at most 50 per video, 300 characters each. The query's vector is the one the searcher already computed for that search (`Searcher.query_vector` keeps the last 32), so confirming makes no model call; if it cannot be embedded the vector stays NULL. The sidecar `confirmed.json` keeps query text, clip index and time, not the vector. When a video record is new and the file exists, the confirmations are restored from it with a NULL vector and the clip referenced by index (its clip id does not exist yet); the next search that runs the confirmed retriever embeds every NULL vector and saves it. Forgetting a lost video deletes its sidecar folder, confirmations included.

`MIN_SIM` = 0.88 was calibrated with the real query embedder: paraphrases and word-order variants scored 0.91 to 0.99 (for example "cat singing" / "a cat is singing" 0.98, "red car turning" / "car turning red" 0.91), the same object doing something else 0.70 to 0.79 ("cat singing" / "cat eating" 0.70, "red car turning" / "red car crashing" 0.77), a colour change 0.73, other object with the same action 0.62, unrelated queries 0.23 to 0.36. A typo inside a word ("cta singing") scores 0.63 and does not match (an exact repeat of the query always does).

Results carry thumbnail, file name, path, matched range, caption, subjects (of the best clip; shown as small tags), actions (of the best clip; shown as small dashed italic chips), names (of the best clip, names and characters together; shown as small bold-outlined chips under the action chips), snippet, languages, translation, similarity, fused score and per-retriever ranks, the video's tags and notes, and timings.

While a job runs the service moves the query embedder to the CPU so queries do not compete with the job's models, and moves it back and reloads the index when the job ends.

## 8. Service

`videosearch serve` starts FastAPI on uvicorn (default `127.0.0.1:8700`). It keeps the index and the query model in memory, runs jobs in a background thread with its own database connection, and serves the JSON API and the web page at `/`.

**Search and lookups**
- `GET /api/search?q=&n=&lang=&all=` results as in `search --json`, plus `all`, `hidden`, and the fusion constants `weights` (per retriever) and `rrf_k` (the page derives each factor's share of a score from them); thumbnails are URLs.
- `GET /api/videos/{video_id}/tags` and `PUT /api/videos/{video_id}/tags` with body `{"tags": ["a", "b"]}` or `{"tags": "a, b"}` replace the manual tags and answer `{video_id, tags}` with the normalised list (404 unknown video, 422 invalid). Search results and the file cards of the Manage tab carry `tags`.
- `GET /api/videos/{video_id}/notes` and `PUT /api/videos/{video_id}/notes` with body `{"notes": "text"}` replace the notes and answer `{video_id, notes}` with the normalised text (404 unknown video, 422 invalid or over 1000 characters; the same origin and host checks as every state-changing request). Search results and the file cards of the Manage tab carry `notes`.
- `GET /api/languages`, `GET /api/status` (inbox ready/waiting/failed counts, library counts, out-of-date counts per stage, model device, running job).
- `GET /api/duplicates` (exact duplicate groups with file cards), `GET /api/neardup` (flagged pairs), `POST /api/neardup/{pair_id}/dismiss`.
- `GET /api/missing`, `POST /api/missing/{video_id}/forget`, `POST /api/missing/forget_all`.
- `GET /api/groups/moves?limit=` the latest automatic group moves.
- `GET /api/failed` files in `<inbox>/_failed`, each with `id`, `file_name`, `path`, `windows_path`, `video_id` (null when no row exists), `stage`, `failed_at`, a one-line `reason` (exception type and message) and the `.log` text as `log` (capped). The file in `_failed` is the source of truth: a `failed` row whose file is no longer there (put back for a retry) is not listed, and a file with no row (registration failed before one existed) is listed from its `.log` alone. `POST /api/failed/{id}/explorer` shows such a file in Explorer; `id` is a hash of the file name and is resolved against the folder listing, so the client never supplies a path.

**Jobs** (one at a time; 409 when busy, including when a command-line run holds the lock)
- `POST /api/ingest`, `/api/upgrade` (`{limit, until: "HH:MM"}`), `/api/backfill` (`{stage: embed | caption | subjects | actions | characters | names | audio | translate, limit, until}`), `/api/rescan`, `/api/neardup` (optional `{all}`), `/api/regroup` (409 if `[groups] enabled` is false).
- `POST /api/jobs/stop`, `GET /api/jobs/current` (kind, stage, files done and total, current file, report), `GET /api/jobs?limit=`.
- Request bodies reject unknown fields. Rescan, near-duplicate and regroup jobs touch only the database (and, for regroup, library folders) and do not move the query model to the CPU.

**Media and open actions**
- `GET /api/thumb/{clip_id}`, `GET /api/video/{video_id}` (HTTP Range so `<video>` can seek; content types fixed per extension). The URLs the API hands out carry `?v=<first 16 hex of the sha256>` and video responses send `Cache-Control: private, no-cache`, because ids can be reused when a library is re-indexed and a browser must never replay a cached copy of another video, `GET /api/path/{video_id}`.
- `POST /api/open/{video_id}`, `/api/open_at/{clip_id}?t=seconds`, `/api/explorer/{video_id}`: they take database ids only; a file no longer at its recorded path gives 404.

**Security.** The service has no login, so:
- `serve` refuses any host that is not loopback.
- Every request's `Host` must be `localhost`, `127.0.0.1` or `[::1]` with the configured port (blocks DNS rebinding).
- Non-GET requests carrying an `Origin` must have a loopback origin on that port (other websites cannot start jobs or open files).
- The client never supplies paths or commands. Request fields are validated; the "open" scripts are constants.
- Page assets are sent with `Cache-Control: no-cache`, so an update shows without a hard reload.

## 9. Web page

`src/videosearch/web/`: `index.html`, `app.js`, `util.js`, `style.css`, a web manifest and PNG/SVG icons. Plain JS, no build step, no external requests, works offline; light and dark follow the system. All text from the API is inserted with `textContent` (never as HTML). It can be installed as a browser app; there is no service worker. Three tabs, kept in the URL hash.

- **Search.** One box (Enter to search; hint: describe a scene, quotes for an exact phrase), language filter, result count. The query is kept in the URL (`?q=`). Each result: thumbnail, file name, matched time range, caption, matched text with highlights, languages, English translation if any, a small "score 87" (0-100, the fused score relative to the top result of that response; the tooltip lists each factor's share and the raw picture-match cosine) next to a muted "found by" line naming the retrievers that contributed, strongest first ("subject: cat" when a subject matches the query), Duplicate and Possible duplicate badges, and "+N more matches in this video" (click a time to seek the preview). Hover on a thumbnail plays a muted preview from the matched time; click for sound (at 40% volume) and controls; browser-unplayable formats show "Preview not available, use Open". Under the subject chips come the action chips (read-only), then the name chips (recognised characters, people, games, shows and brands; read-only; "name" in the found-by line), then the video's manual tags show as outlined chips (a different style from the subjects) and a muted "Your notes: ..." line (cut to about 200 characters, full text as tooltip). The button row has Open (default player), Open at m:ss (VLC), Show in Explorer, Copy path and "✎ Add text" (or "✎ Edit text" when the video has tags or notes): it opens an inline panel with a Tags field (comma-separated) and a Notes textarea (1000 characters, placeholder text), Save and Cancel; Ctrl+Enter saves, Escape cancels; Save writes both through the API and the card updates without re-running the search. The file cards of the Manage tab have the same control (one shared function in `app.js`). Failures appear inline; failures appear inline. When the cutoff leaves nothing the page says "No good matches" and offers "Show weaker matches".
- **Manage** (`#manage`; `#duplicates` also opens it). Sections, in order: *Possible duplicates* (pairs as file cards with a "Not a duplicate" button; a dismissed pair stays dismissed); *Exact duplicates* (each original with its copies as cards; a copy whose file is gone has a "missing" badge and no actions); *Deleted* (videos the last rescan did not find, with "Forget" and "Forget all"); *Failed to ingest* (files in `_failed` with count, failed stage and time, the one-line reason, a "Details" toggle with the log, Windows path, Show in Explorer and Copy path; hint: fix the cause, then move the file back into the inbox to retry; empty state "No failed files"); *Recent group moves* (last).
- **Ingest.** Inbox files (ready and still copying) and library counts, out-of-date counts per stage; run options (limit, stop time); buttons Ingest now, Upgrade library, Rescan library, Find possible duplicates, Regroup now, and per-stage back-fills; live job progress with Stop; the rescan and regroup reports; recent jobs. If a command-line run holds the job lock the page says so. Polling is 1.5 s while a job runs, 4 s idle, 15 s when the tab is hidden. When a job ends the current search is re-run.

## 10. Windows integration

- **Paths.** Files live on the Windows side, so every payload with a file `path` (WSL form) also carries `windows_path`, and the page shows only the Windows form (cards, Deleted list, rescan and regroup reports). `/mnt/<drive>/...` maps to `<DRIVE>:\...` directly; other paths go through `wslpath -w` (cached); if that fails the path is shown unchanged. The command line keeps WSL paths.
- **Launching programs** (`winopen.Launcher`). Open (default app, through `explorer.exe <file>`), open at a time (a configured VLC with `--start-time`) and Show in Explorer (`explorer.exe /select,<file>`) all go through `powershell.exe Start-Process`. The script text is constant; the path, executable and start time travel in environment variables listed in `WSLENV`, so emoji, accents and quotes survive. Calling these programs directly from WSL breaks (quoting of `/select,`, extra console windows). When the service is started by systemd the Windows folders are not on `PATH`, so the launcher falls back to the standard System32 locations. The process runner and path converter are injectable, so tests check the exact command and environment without starting anything.
- **Start shortcut** (`shortcut.py`). Generates a `.bat` from the current environment (WSL distro from `$WSL_DISTRO_NAME`, this checkout, the config in use, the port). It checks `/api/status` with `curl.exe`; if the service is down it starts `videosearch serve` through `wsl.exe` in a minimised console window, polls up to 60 s, then opens the page. The window is what keeps WSL awake, so closing it stops the service. Output goes to the data folder by default, or the Start Menu / Desktop. Generated files hold machine-specific values and are git-ignored; `scripts/windows/videosearch-start.example.bat` is the template for hand editing.
- **Autostart** (`autostart.py`). A systemd user unit running `videosearch serve` (`Restart=on-failure`) plus user lingering so it starts when WSL boots; optionally (`--wsl-at-login`) a generic Startup shortcut `Start WSL.lnk` running `conhost.exe --headless wsl.exe -d <distro> --exec sleep infinity` to keep the distro alive from Windows login. Only the web service starts: no ingest and no model is loaded until the first search. Command runners and folder lookups are injectable.

## 11. Duplicates, rescan, forgetting and grouping

**Exact duplicates.** Same sha256 as an indexed video. Recorded as a `duplicate` row pointing at the original; the new copy still moves into the library and is shown in Manage and as a badge on the original's results. Duplicate records borrow the original's probe data, clips and thumbnails. Nothing is deleted.

**Possible duplicates** (`neardup.py`). Re-encoded, resized or lightly edited copies have different hashes but nearly identical clip vectors. The score of videos A and B: for each clip of A the best cosine to any clip of B, averaged; the same the other way; the smaller of the two. A pair is flagged when the score is at least `[duplicates] near_threshold` (0.90) and the durations are within `near_min_duration_ratio` (0.5, shorter over longer). To scale, a first pass finds candidates from per-video mean vectors (the 10 nearest above `near_threshold - 0.10`, chunked matrix products) and only those get the exact score. The check is incremental (`near_dup_checked`): after an ingest or an upgrade that embedded something, only new videos are compared with the whole library. `videosearch neardup [--all] [-v]` and `POST /api/neardup` run it by hand; `--all` redoes every video and recomputes flagged pairs (dismissed ones are kept). Pairs involving a missing, duplicate or unindexed video are ignored in queries. CPU only; only the database changes.

**Rescan** (`rescan.py`). Brings the database back in step with the library folder after moves, renames and deletions made in Explorer. It reads only the database and the library (recursively, skipping `_failed`, hidden folders, non-video names and files modified within `stable_seconds`) and never moves, renames or deletes a video.
- A record whose file is at its recorded path with the same size and modified time is trusted without being read (a different size or time at that path is hashed).
- A record whose file is gone is matched by sha256 among unclaimed library files: same size (and time) first, then other files of that size (size is a necessary condition, so other files are never read). A match updates the path and file name (the keyword index follows).
- An original whose file is gone while a duplicate record's file remains is pointed at that copy; the copy's row is dropped, never its file.
- A record found nowhere is marked `missing`: hidden from search, index kept; a later rescan (or ingesting the file again) restores it with no re-ingest.
- An unclaimed library file is recorded as a duplicate if it copies an indexed video whose own file exists; otherwise it is listed as unindexed (rescan does not ingest; move it to the inbox).
- A file found in a different group folder than recorded is a user move: it is locked against regrouping. Found in the unsorted folder or the library folder itself, it is unlocked.
- When it found moved or new files, the service and the CLI run a regroup pass afterwards.

**Forgetting** (`manage.py`, `forget-missing`, Manage > Deleted). Removes videos flagged missing from the index for good: the `videos` row, its clips (triggers clean the keyword indexes and vectors), stage markers and near-duplicate rows, in one transaction; then the sidecar folder `sidecars/<sha256>/`, only if no other record shares the sha256 and only that one folder directly inside the sidecars folder (checked on resolved paths). An original whose duplicate record's file is still present is refused (409; a rescan promotes the copy). No video file is touched.

**Automatic grouping** (`groups.py`). Fully automatic; there is nothing to approve. Folders follow what is in the videos, using the clip subjects (`clips.subjects`, see the subjects stage). One run:
1. **Subject profile.** A subject's weight per clip is its position weight (1.0, 0.6, 0.4, 0.3, 0.2) times the clip's share of the video's duration (equal shares when a duration is missing), summed over the clips. The primary subject is the heaviest (ties: first appearance, then alphabetical). A small generic set (`person`, `man`, `woman`, `child`, `character`, `animal`, `video game`) gives way when a specific subject has at least half the primary's weight; a video with only generic subjects keeps a generic primary. A video with no subjects (stage not run) is never moved.
2. **Group key.** A folder's key is the most common primary subject among its members (locked members count), derived each run. A folder named "<key> <other>" whose members have that other subject has the two-part key (a split folder). Folders with the same key merge into the one with the most primaries of that subject.
3. **Assignment.** An unlocked video stays when its folder's key is among its subjects with at least 40 percent of the primary's weight (a generic subject counts only as primary). Otherwise it goes to the folder keyed by its primary subject (a two-part folder first when it has the second subject too). If none exists and at least `min_group_size` such videos exist, a new folder named after the subject is created ("cat", "minecraft"; made Windows-safe and unique). Otherwise, in order: a folder keyed by another decent subject of the video; the folder of its primary's **broad category** (`subjects.CATEGORIES`: "animal", "vehicle", "video game", "person", "food" ..., plain data that is easy to extend), created when at least `min_group_size` leftover videos share the category; a folder keyed by any decent secondary subject, a generic one too ("man, hat" can sit in "man"); else the unsorted folder. A category folder is keyed by the category name and keeps a video only while that video's own subject has no folder and fewer than `min_group_size` peers, so three penguins in "animal" split out into "penguin" on the next run and a cat goes to "cat", not "animal". A leftover folder under `min_group_size` with no locked member and a name unrelated to its key is dissolved.
4. **Big folders.** A folder above `max_group_size` (150) gives the members sharing its most common secondary subject to a new folder "<key> <secondary>" when both parts keep at least `min_group_size`; repeated while possible. Locked members never move; two-part folders are not split again.
5. **Near-duplicates together.** For every pair in `near_duplicates` with status `flagged` or `dismissed`, chains are joined (union-find) into one folder: a locked video, or one without subjects, anchors; otherwise the lowest id; a real folder is preferred over the unsorted folder. This runs after the assignment.
6. Exact-duplicate copies follow their original; a folder the run emptied is removed with `os.rmdir` only (the unsorted folder never is).

**Renames.** Before planning, an existing folder that is the strongest of its key (at least two members have the key as primary), has no locked member and is not named after the key yet is renamed to the key subject (" 2", " 3" when taken) instead of moving its files: `os.rename` of the folder, then one transaction updates every path inside and writes `group_moves` rows (reason `renamed`). A rename that fails (a file open in a player) is logged, counted as failed and retried next run; the database is untouched then.

The assignment repeats in memory (at most 4 rounds) until nothing changes, then files move, so a second run on unchanged data moves nothing. Moves never overwrite; the path update and a `group_moves` row share one transaction; a failed move is logged and retried next run. The sizes are the only settings (`min_group_size`, `max_group_size`); the old `assign_threshold`, `move_margin` and `cluster_threshold` keys are ignored with a warning if still present in a config file.

**The user's moves win.** A video the user moved into a group folder is locked (set by rescan): never moved automatically, but it still counts toward its folder's key. Moving it back to the unsorted folder or the library folder unlocks it. The program's own moves update the stored path in the same transaction, so a rescan never mistakes them for the user's. `videosearch regroup [--dry-run] [-v]`, `POST /api/regroup` and the "Regroup now" button run a pass; one also runs after ingest, upgrade and an `embed` back-fill, and after a rescan that found moved files. With `[groups] enabled = false` finished files go to the library folder itself and nothing is regrouped.

## 12. Evaluation and experiments

**Labelled set on a real library.** Besides `eval/queries.example.txt`, a git-ignored file in `local/eval/` holds about 40 labelled queries on a real library of about 155 videos: descriptive queries written from sampled frames (not from captions, which would favour the caption-based retrievers), name queries and on-screen text queries. It is the reference for search changes. Measured with it: adding the subject, action and names retrievers at weights 0.8 / 0.8 / 1.2 with subject hits exempt from the cutoff took Recall@1 from 85% to 72% (descriptive 78% to 59%) and wrong videos shown from 4.8 to 11 per query; the current weights (0.2 / 0.1 / 0.4) without the subject exemption give 82% (descriptive 74%), Recall@5 100% and 6.1 wrong videos, and keep the queries only those retrievers answer at rank 1. Name and on-screen text queries were at Recall@1 100% before and after.

**Eval** (`eval.py`, `videosearch eval QUERIES.txt`). A query file has one query per line: `query | expected ; alternative`, with `#` comments and an optional type prefix (`descriptive` default, `spoken`, `text`, `exact`, `nonenglish`). An expected video is a distinctive part of its file name, matched ignoring case, Unicode form and punctuation, against both the name at arrival and the current name; a pattern matching no video or several videos is reported with its line number and skipped. Metrics are per video in page order: Recall@1, 5 and 10 and MRR overall and per type, with the rank of the first correct video taken with the cutoff off; separately, the share of queries whose correct video survives the cutoff, the precision of what is shown (first 20, cutoff on) and the mean number of wrong videos shown. A `Variant` describes one way of searching (which retrievers, weights, optionally its own vector matrix and a rerank function). Built-in variants: `default` (the search defaults), `vector`, `hybrid` (keyword on every query), `keyword`, `hybrid_equal` (keyword weight 1.0); the experimental vector variants (`audio`, `rich`, `composed*`, and their `_hybrid` forms) run only when asked for. The query model loads once and variants share the same query vectors. `eval/queries.example.txt` shows the format.

**Experiments** (`experiment.py`, `videosearch experiment ...`). Never change the default pipeline; outputs go to `sidecars/<sha256>/exp/`. They cover alternative captions (`caption2`, `caption-visual`), speech summaries and renderings (`speech-summary`, `speech-tr`, `speech-wtr`), and alternative embedding texts (`embed --name ...`). They were used to choose the current embedding text and are kept so alternatives can be measured against the live index. Each takes the job lock and loads one model at a time.

## 13. Module map

| Module | Responsibility |
|---|---|
| `cli.py` | Command-line entry point (`videosearch`), argument parsing, `--until` parsing, Ctrl-C handling, logging setup. |
| `config.py` | Loads and validates `config.toml` (folders, ingest, search, duplicates, groups, players). |
| `db.py` | SQLite connection, migrations, `meta` helpers. |
| `inbox.py` | Video file detection and the ready/waiting split of the inbox. |
| `fsutil.py` | sha256, collision-safe moves, atomic JSON writes. |
| `joblock.py` | The cross-process one-job-at-a-time lock. |
| `ingest.py` | Stage classes, the batch runner, back-fill and upgrade, stage versions and dependencies, stop signal. |
| `probe.py` | ffprobe wrapper. |
| `transcribe.py` | faster-whisper transcription, language ID, hallucination guard, translation helpers. |
| `segment.py` | Clip planning (shot detection, merge, split, overlap). |
| `ocr.py` | Keyframe OCR, per-script re-reads, text language ID. |
| `frames.py` | ffmpeg frame decoding and thumbnails. |
| `audio.py` | Audio notes (language, rate, loudness, sound tags). |
| `caption.py` | Caption prompt for the 8B model, the 2B captioner (Qwen3-VL-2B-Instruct) with the subjects and actions prompts, cleaning; experiment helpers. |
| `subjects.py` | Normaliser for clip subjects (`normalize_subjects`, `canonical`), shared by the stage and the search. |
| `actions.py` | Action phrases: reply normaliser, mouth reply parser, derived singing/talking note, verb stems and phrase matching for the action retriever. |
| `names.py` | Named things: character-tag normaliser and thresholds, the tagger and namer model wrappers (lazy imports), reply parser, name matching for the names retriever. |
| `tags.py` | Manual tags: normalisation, matching rules, database and sidecar storage. |
| `notes.py` | Manual notes: normalisation, piece splitting, word matching, piece vectors, database and sidecar storage. |
| `embed.py` | Clip embedder, embedding text, vector storage and rebuild. |
| `search.py` | `Searcher`: in-RAM vectors, keyword retriever, gate, fusion, cutoff, grouping by video, snippets. |
| `service.py` | FastAPI app, job manager, security checks, media and open endpoints. |
| `web/` | The page (HTML, JS, CSS, manifest, icons). |
| `winopen.py` | Windows path display and program launching from WSL. |
| `shortcut.py` | Start-shortcut `.bat` generation. |
| `autostart.py` | systemd user unit and optional Startup shortcut. |
| `neardup.py` | Possible-duplicate detection. |
| `rescan.py` | Re-matching library files after moves, renames and deletions. |
| `manage.py` | Forgetting missing videos. |
| `groups.py` | Automatic grouping into subfolders. |
| `eval.py` | Evaluation harness. |
| `experiment.py` | Alternative captions and embeddings for comparison. |

## 14. Tests

`tests/` (pytest; `uv run pytest -q`) runs without a GPU, model downloads or the network: models, process runners, Windows folder lookups and the program launcher are injected as fakes, and the shared test config turns grouping off so tests use a flat library. Files follow the modules: `test_config`, `test_db` (migrations, triggers), `test_ingest` and `test_stop` (stage order, resume, duplicates, failures, stop and limits), `test_upgrade` (out-of-date detection and back-fill order), `test_segment`, `test_transcribe`, `test_ocr`, `test_audio`, `test_caption`, `test_subjects` (normaliser, migration, stage and back-fill, subject retriever), `test_actions` (reply and mouth parsing, derived notes, stems and matching, migration, stage and back-fill, action retriever), `test_names` (tag normalisation, reply parsing, name matching, migration, both stages and back-fill, the `names` command, names retriever and API fields), `test_tags` (normalisation, matching and ranking, migration, sidecar and re-ingest, API, CLI), `test_notes` (normalisation, pieces, word matching, migration, sidecar and re-ingest, notes retriever with lazy piece vectors and the cutoff exemption, API, CLI), `test_embed`, `test_search` (retrievers, gate, cutoff, grouping), `test_eval`, `test_experiment`, `test_service` (API, security checks, jobs, launches), `test_rescan`, `test_neardup`, `test_manage`, `test_groups`, `test_shortcut`, `test_autostart`. `tests/web_util_check.js` checks the page's pure helpers with Node.
