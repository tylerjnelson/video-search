# Deferred and open work

Everything from the original build plan (archived in [`archive/build-plan.md`](archive/build-plan.md)) that was not built, not run or not finished, plus the known limits that are worth tracking. The current design is in [`architecture.md`](architecture.md).

## 1. Tuning on a real, large library

All of these values were chosen on a small test library (a few dozen clips). They are config keys so they can be changed without code edits, but none has been checked on a large library.

| Setting | Value | What to check |
|---|---|---|
| `[search] min_similarity` | 0.30 | Cosine floor for results without a strong keyword hit. Good matches scored about 0.4 to 0.5 on the small set. Needs a library big enough that wrong videos actually compete. |
| `[search] similarity_margin` | 0.12 | Maximum distance below the best cosine of the query. Same check. |
| `notes.MIN_SIM` | 0.62 | Cosine for a notes meaning hit, calibrated on a few sample notes. Check against real notes once there are some: paraphrases that miss, or one-word searches that pull in every note mentioning the word. |
| `search.DEFAULT_WEIGHTS` subject / action / names | 0.2 / 0.1 / 0.4 | Tie-breaker weights chosen on a labelled set of about 40 queries (architecture section 12). Descriptive Recall@1 is still a few points under vector plus keyword alone (74% against 78%); re-check when the set grows, and try matching only strong action and full name hits instead of every weak one. |
| `names.CHARACTER_MIN`, `names.looks_drawn` | 0.85, caption words | The tagger's cutoff and its drawn-footage gate. On about 155 videos every kept hit on drawn footage was right and the gate removed the two hits on real people; a clip whose caption fails to say "anime", "animated", "cartoon", "game" or "character" loses its tagger names. |
| `search.RARE_MAX_SHARE`, `RARE_MIN_CLIPS` | 3%, 2 clips | When one shared word may make a partial tag match. Set from word counts on about 186 clips ("man" 46%, "my" 13%, "top" 6%; a name or game title under 1%). A much larger library will need a re-check. |
| `notes.MIN_WORD_HITS` | 2 | Shared words a note needs for a word hit; single-word searches count only by meaning. |
| `transcribe.choose_main` | large-v3 main; turbo main if large-v3 is discarded and turbo is not, or the languages differ and large-v3 is less sure | Provisional: measured on 152 videos where the models disagreed on about two thirds; neither is always right and confidence scores did not separate failures. Check how often the second model's also-heard words find a clip that the main text misses, and whether a different rule (e.g. a higher language-probability margin) picks better. Credit-line prefixes and the stock-phrase list (`transcribe.CREDIT_PREFIXES`, `STOCK_PHRASES`) grow as new invented lines show up. |
| `[search] keyword_weight` | 0.5 | RRF weight of the keyword retriever. Weight 1.0 gave identical results on the small set, so it was never separated from 0.5. |
| `[duplicates] near_threshold` | 0.90 | Measured on a scratch library of a few dozen videos plus generated copies. Synthetic test patterns scored as low as 0.72 against their own copies, so heavily edited, uniform content may be missed; natural footage was cleanly separated (0.955 and up against 0.46 and below). Re-check on real data. |
| `[duplicates] near_min_duration_ratio` | 0.5 | Only a guard against short-against-long pairs; not tuned. |
| `[groups] min_group_size` | 3 | Smallest new group. |
| `[groups] max_group_size` | 150 | A bigger group is split by its most common secondary subject. |
| `groups.GENERIC`, `DECENT` (0.4), `GENERIC_RATIO` (0.5), position weights | | Constants in `groups.py`, chosen after one dry run on a small real library (about 150 videos). Check the generic set, how much weight makes a second subject count, and the category map (`subjects.CATEGORIES`, built from the subjects of about 150 videos plus common sense): on that library the broad categories took the unsorted share from 62 of 155 to 7, but "man" became a large catch-all folder through the generic last-resort rule, and subjects outside the map (names of people, abstract words) stay unsorted. |

Grouping now depends on the subjects stage: folder quality is only as good as the captioner's subject lists and the `subjects.SYNONYMS` table (one word per thing). Two-part split folders and the merge of same-key folders are untested at scale.

Other numbers that are estimates until a real batch runs:
- Ingest throughput. Per-stage timings were measured on a handful of clips; the plan's estimate of roughly 500 clips an hour is to be confirmed on the first large batch, including GPU throttling on sustained runs.
- Memory and query latency with the whole clip matrix in RAM at 100k clips and beyond (about 4 KB per clip in float16; brute-force cosine measured at about 0.4 s per 100k clips).

## 2. Evaluation work not done

The first eval set was 23 descriptive queries over a library of about 20 videos (29 clips). A second, git-ignored set of about 40 queries (descriptive, name and on-screen text) on a real library of about 155 videos now exists (architecture section 12); one query is still worth about 2.5 points of Recall@1, so results are signals, not decisions. Spoken and non-English queries are still missing.

- **Bigger, more varied eval set.** The original target is at least 30 queries split across visual, spoken, on-screen text, exact string and non-English content, with known correct answers. Only the descriptive type exists. The harness (`videosearch eval`) already supports the other types; what is missing is the queries and a library large enough for them to mean something.
- **Per-type recall targets.** The exit criterion "per-type recall is acceptable" has no target yet; it was to be set after a baseline on the larger set. The chosen configuration is stored in `meta` (embedding model, revision, settings, instructions), but no accepted-quality figure is recorded.
- **Experiments never run:**
  - fused (frames plus text) against frames-only embedding;
  - RRF and keyword weights at scale, and the keyword gate thresholds (all terms for 1 or 2 terms, at least half for 3 or more);
  - reranker on or off (the search has a rerank hook but no reranker is wired in; the plan's candidate was a 2B multimodal reranker, with text-only mode measured at about 33 ms per candidate and frames plus text at about 0.6 s per candidate, too slow for interactive use);
  - frame caps and frame size (the cap of 32 frames at 768 px was set by the model's input limit, not by retrieval quality);
  - a second visual-only vector from another embedder (Clipstral) as an extra retriever.
- **Revisit with spoken and non-English queries.** Whisper translation of non-English speech was adopted although the gain was within one query of noise; the speech-summary variants were dropped on the small set. Both decisions should be rechecked once the eval set has spoken and non-English queries.
- **Embedding the file name.** The file name is searched through the keyword index but not embedded. Whether adding it to the embedding text helps was never tested.
- **Relevance cutoff on real data.** The cutoff could not be tuned on the small library (about 2.5 wrong videos still shown per query). See section 1.

## 3. Phase 4: sound-event vector (optional)

Not started. The idea is a per-clip audio-event embedding (for example Ovis-Omni-Embedding, about 7 GB of weights plus activations) with its own vector table, a third retriever in the RRF fusion, and a text-to-audio query path.

- Needs **sound queries** (sound effects, music, a specific song) in the eval set first; there are none.
- Keep it **only if it improves results** on that query type without hurting the others.
- Open question from the plan: whether the model's joint video plus audio input is documented well enough to use. Text audio notes (language, speech rate, loudness, AudioSet tags) already cover part of this need and are part of the embedding text.

## 4. Not verified end to end

Most of the Windows side was exercised in a live test (ingest from the page, same-name re-encode, near-duplicate flags and their dismissal, exact-duplicate groups, rescan of a rename, a move and a deletion, systemd autostart after the distro started, the open, open-at, Explorer and copy-path actions, previews and the app install). What was not reported as checked:

- Starting the service by double-clicking the generated `.bat` (its pieces were checked from WSL one by one; the whole file was never run, since it opens windows).
- `autostart install --wsl-at-login` on a real Windows login: the Startup shortcut that keeps the distro running, and that the service is then up without anything being clicked.
- `autostart remove --include-wsl-startup` against a real Startup folder.
- Non-Latin on-screen text on real footage. The per-script OCR re-run was verified on generated videos; the real samples had Latin text only.
- The preview copy of videos whose picture size changes was checked by its frame sizes and frame count, not watched in the browser that flickered on the original.
- Show in Explorer reusing an open folder window, selecting the file and coming to the front was checked from WSL (selected item and foreground window read back through the Shell and user32), not clicked from the page.
- Pause and Resume were checked with a scripted job and, live, with nothing running (GPU memory went from about 4.3 GB to 0.3 GB); pausing a real ingest mid-stage from the page and resuming it was not tried.
- The Browse tab was checked through its API on the live library (all videos, by folder, about 20 ms) and its page script by eye; scrolling the full grid in the browser was not tried.
- Playback of codecs the browser cannot decode (some mkv, avi, HEVC) is handled by a "Preview not available, use Open" message; an optional low-resolution preview transcode was never built.

## 5. Known limitations

- **Rescan, same-size swap.** Two files of exactly the same size and modified time that swap names are not noticed, because the quick check (size and mtime at the recorded path) passes without reading them.
- **Near-duplicates, partial copies.** A video that is a small part of a longer one is not flagged (the longer video's side of the score is low, and the duration guard also applies). The score is symmetric by construction.
- **Keyword coverage window.** Term coverage for the keyword gate is computed only over the top 100 BM25 hits per index.
- **Short terms.** The trigram index needs at least 3 characters, so one or two CJK characters match only through the vector retriever.
- **Translation not searchable by words.** The English translation of non-English speech is embedded and shown, but is not in the keyword index.
- **Time limit overrun.** A single long file can run past `--until` by the length of its current stage; stops are checked between files.
- **Per-segment language detection.** Speech language is stored once per video. The database has a `speech_langs` column for further languages in a mixed-language file, but nothing fills it.
- **Language detection on short or musical audio** is unreliable. Low-confidence results are stored as "unknown" and the transcript is discarded.
- **OCR on stylised captions** (heavy fonts, outlines, emoji) can be poor; the embedding model also reads text from frames, which softens this.
- **Captioner reliability.** The small captioning model can mix up roles or invent action details; the caption is only one of several signals in the embedding text.
- **Action phrases.** The derived "singing along to music" note follows a yes from the mouth question, which also fires on clips where someone plays an instrument or only moves their lips; common verbs (moving, looking) match many clips, which is why the action weight is low.
- **Names coverage.** The names model knows popular games, shows, brands and some well-known people, but misses many real people and anything niche or recent, and sometimes pads a reply with related titles. The tagger covers drawn characters only. Names specific to a library need a tag or a note (or the learning-from-examples work in section 6).
- **First search after saving a note** embeds the note's pieces on the spot, so it can be slower.
- **First search after the service starts** loads the query model from disk (20 s to 2 min on a slow disk); start-up loads no model on purpose. Idle unloads keep it in system memory, and a job's end reloads it in the background.
- **Ingest does not wait for arriving files.** A file still being copied or downloaded (or one that does not yet read to its end) is skipped by that run and counted as waiting; the next click picks it up. A file that still does not decode after 10 minutes unchanged is handled as damaged.
- **Show in Explorer and the Alt key.** To bring Explorer to the front from a background process, the launcher taps Alt; a program that reacts to a lone Alt press could see it.
- **Pause waits for the current step.** A pause takes effect between files, like Stop, so a long step on one file (a long transcription or caption) finishes first. The service's own memory (libraries, the clip vectors) stays in use; only the models are freed.
- **Library folder edits during a run.** Ingest touches only the inbox. A library change made while a job runs is picked up by the next rescan.
- **No live folder watching.** Windows changes under `/mnt/c` are not seen by inotify, so the inbox is scanned only when a run starts.
- **Shot detection quality.** PySceneDetect's adaptive detector is used as is; a stronger detector (TransNetV2) was kept as a fallback in case cuts turn out poor on real content.
- **Speech models.** Word-level speaker labels (a WhisperX style pipeline) were left out.
- **Damage in the middle of a file.** A damaged end is trimmed at probe time, but a file that stops decoding part-way and plays again later keeps its full length; a clip lying wholly inside the broken part has no frames and fails the file.
- **Transcripts without word times.** When faster-whisper's word alignment crashes, that model's transcript is kept without word timestamps: its segments go to clips whole (by midpoint), and the speech-rate note has no words to count from that transcript.
- **Videos whose picture size changes.** Every frame is stretched to the stream's declared size, as a fixed player window shows it; frames meant to be seen small or squashed look stretched to the models. The page's preview copy keeps them as made (letterboxed), but sizes are found from keyframes only; a codec that changes size between keyframes (possible in VP9) would be missed and play from the original file.

## 6. Learning from examples

Not started. The names stages recognise only what their two models already know; anything else (a character, person or object that is specific to the library) can only be named by hand with a manual tag. Two ways to spread such a name over the library:

- **Suggest a user tag on look-alike clips.** When a user tags a video (or confirms a clip), compare that clip's frame vectors with the other clips' vectors and offer the same tag on clips that are close enough, to be accepted or rejected one by one. Needs a similarity threshold tuned on real data and a place in the page for the suggestions; accepted tags would be stored like any manual tag.
- **Face grouping.** Detect and embed faces per clip, cluster them into anonymous groups, and let naming one face cluster name it everywhere (a name per cluster, applied to every clip in it). Needs a face model with a suitable licence, a cluster store that survives re-ingest, and a way to merge and split clusters.

Both would feed the existing `names` retriever (or the tag retriever) rather than add a new one.

## 7. Scale, if the library grows very large

- Brute-force cosine over an in-RAM matrix is fine at tens of thousands of clips. Beyond roughly a million clips, or if queries get slow, switch to an approximate index (for example FAISS HNSW) behind the same `Searcher` interface.
- The larger 8B embedding model does not fit in bf16 within a 16 GB VRAM budget; only revisit with 8-bit quantisation.
- Model churn: new embedders appear often. Sidecars and per-stage versions make swapping cheap (`videosearch upgrade` redoes only the stages that changed), but a swap has not been exercised.

## 8. Removed, not planned

- **Playlist export** (a `.m3u8` download, "Open as playlist" from results and `search --m3u`) was built and then removed: the page is used to find and open single videos, so a play-all queue added buttons and an API without a use. It can be recovered from the version history.
- **Native Windows or tray application.** The browser page covers all controls. Revisit only if the browser flow feels lacking.
- **Deferred captions** (`ingest --skip-captions`). Captions are now a required stage because they are part of the embedding text.
- **Speech summaries and small-model translations** as embedding input (written by the captioning model): dropped because it invents and mistranslates. Whisper's own translate task is used instead.
- **A service worker** for the installed web app: not needed for the install prompt in current browsers, and a caching worker would stop page updates showing at once.
