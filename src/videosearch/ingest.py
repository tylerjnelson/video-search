"""Ingest runner: register inbox files, run stages, move files out of the inbox.

A run is stage-major: every stage processes the whole batch before the next
stage starts, so each model is loaded once per batch. Each finished stage is
recorded in `video_stages`, so an interrupted run resumes where it stopped.
Files stay in the inbox until every stage is done, then move to the library;
a file whose stage fails moves to `<inbox>/_failed/` with a `.log` next to it.

Optional stages (captions) can be skipped at ingest and back-filled later on
files already in the library (`Ingest.backfill`). They are not part of
`pipeline_version`, since nothing downstream depends on them. Embedding is
required but can also be back-filled, for files ingested before it existed.

A run can be stopped early by a time limit or a stop request (first Ctrl-C).
The check happens before each file at each stage, so a stop always comes at
the end of a file's stage. Files that finished every stage still move to the
library; the rest stay in the inbox and resume on the next run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, caption, db, embed, frames, ocr, segment, transcribe
from .config import Config
from .fsutil import move_unique, read_json, sha256_file, unique_destination, write_json
from .inbox import scan_inbox
from .probe import as_dict, probe

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- stages

def _free_gpu() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _clips(con: sqlite3.Connection, video_id: int) -> list[tuple[int, float, float]]:
    return [tuple(r) for r in con.execute(
        "SELECT idx, start_s, end_s FROM clips WHERE video_id=? ORDER BY idx", (video_id,))]


@dataclass
class Video:
    id: int
    path: Path
    sha256: str
    sidecars: Path  # data/sidecars/<sha256>/


class Stage:
    """One processing step. Subclasses set `name`/`version` and implement `run`."""

    name: str = ""
    version: str = "1"
    optional: bool = False  # can be skipped at ingest and back-filled later
    backfillable: bool = False  # required stages that can still be back-filled (embed, audio)
    # False: not part of `pipeline_version` (nothing downstream depends on the output)
    in_version: bool = True
    # Stages whose output this one builds on; redoing any of them redoes this stage.
    # None means every earlier stage.
    needs: tuple[str, ...] | None = None

    def load(self) -> None:  # e.g. load a model onto the GPU
        pass

    def unload(self) -> None:
        pass

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        raise NotImplementedError


class ProbeStage(Stage):
    name = "probe"
    version = "1"

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        info, raw = probe(video.path)
        write_json(video.sidecars / "probe.json", raw)
        con.execute(
            "UPDATE videos SET duration=?, fps=?, width=?, height=?, vcodec=?, acodec=? WHERE id=?",
            (info.duration, info.fps, info.width, info.height, info.vcodec, info.acodec, video.id),
        )
        log.debug("probe %s: %s", video.path.name, as_dict(info))


class TranscribeStage(Stage):
    """Speech-to-text and spoken language; writes `transcript.json`."""

    name = "transcribe"
    version = "1"

    def __init__(self, model_factory=None):
        self._factory = model_factory
        self.model = None

    def load(self) -> None:
        self.model = (self._factory or transcribe.load_model)()

    def unload(self) -> None:
        self.model = None
        _free_gpu()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        acodec = con.execute("SELECT acodec FROM videos WHERE id=?", (video.id,)).fetchone()[0]
        if acodec:
            result = transcribe.transcribe(self.model, transcribe.extract_audio(video.path))
        else:
            result = {"language": transcribe.UNKNOWN, "language_prob": 0.0,
                      "segments": [], "discarded": None, "no_audio": True}
        write_json(video.sidecars / "transcript.json", {
            "version": self.version, "model": transcribe.MODEL, **result,
        })
        con.execute(
            "UPDATE videos SET speech_lang=?, speech_lang_prob=? WHERE id=?",
            (result["language"], result["language_prob"], video.id),
        )
        if result["discarded"]:
            log.info("transcribe %s: discarded (%s): %r", video.path.name,
                     result["discarded"]["reason"], result["discarded"]["text"][:80])
        log.debug("transcribe %s: %s %.2f, %d segment(s)", video.path.name,
                  result["language"], result["language_prob"], len(result["segments"]))


class SegmentStage(Stage):
    """Split the video into clips; writes `clips.json` and the `clips` rows.

    Each clip row also gets the transcript words that fall inside it.
    """

    name = "segment"
    version = "2"

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        duration = con.execute("SELECT duration FROM videos WHERE id=?", (video.id,)).fetchone()[0]
        cuts: list[float] = []
        method = "whole"
        if duration > segment.WHOLE_FILE_MAX:
            method = "shots"
            try:
                cuts = segment.detect_shots(video.path)
            except Exception as e:  # unreadable by OpenCV: split on time/transcript only
                log.warning("shot detection failed for %s: %s", video.path.name, e)
                method = "fixed"
        transcript_path = video.sidecars / "transcript.json"
        transcript = read_json(transcript_path) if transcript_path.exists() else {}
        sentences = segment.sentence_ends(transcript_path)
        clips = segment.plan_clips(duration, cuts, sentences)

        write_json(video.sidecars / "clips.json", {
            "version": self.version,
            "method": method,
            "duration": duration,
            "shot_cuts": [round(t, 3) for t in cuts],
            "clips": [{"idx": i, "start": c.start, "end": c.end} for i, c in enumerate(clips)],
        })
        con.execute("DELETE FROM clips WHERE video_id=?", (video.id,))
        con.executemany(
            "INSERT INTO clips(video_id, idx, start_s, end_s, transcript) VALUES (?, ?, ?, ?, ?)",
            [
                (video.id, i, c.start, c.end, transcribe.clip_text(transcript, c.start, c.end))
                for i, c in enumerate(clips)
            ],
        )
        log.debug("segment %s: %s, %d cut(s), %d clip(s)",
                  video.path.name, method, len(cuts), len(clips))


class OcrStage(Stage):
    """On-screen text per clip and text language; writes `ocr.json`."""

    name = "ocr"
    version = "2"  # 2: Han, kana and Hangul weigh more toward the text-language minimum

    def __init__(self, reader_factory=None):
        self._factory = reader_factory
        self.reader = None

    def load(self) -> None:
        self.reader = (self._factory or ocr.Reader)()

    def unload(self) -> None:
        self.reader = None

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        result = ocr.ocr_video(self.reader, video.path, _clips(con, video.id))
        write_json(video.sidecars / "ocr.json", {"version": self.version, **result})
        con.executemany(
            "UPDATE clips SET ocr_text=? WHERE video_id=? AND idx=?",
            [(text, video.id, int(idx)) for idx, text in result["clip_text"].items()],
        )
        con.execute("UPDATE videos SET text_lang=? WHERE id=?", (result["language"], video.id))
        log.debug("ocr %s: %d frame(s), language %s %.2f, scripts %s", video.path.name,
                  len(result["frames"]), result["language"], result["language_prob"],
                  result["scripts"] or "-")


class ThumbStage(Stage):
    """One JPEG thumbnail per clip, from the frame at the clip's middle."""

    name = "thumbs"
    version = "1"

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        rows = []
        for idx, start, end in _clips(con, video.id):
            img = frames.extract_frame(video.path, (start + end) / 2, frames.THUMB_MAX_SIDE)
            if img is None:  # middle past the last decodable frame: use the start
                img = frames.extract_frame(video.path, start, frames.THUMB_MAX_SIDE)
            if img is None:
                raise RuntimeError(f"no frame for the thumbnail of clip {idx}")
            rel = f"thumbs/{idx}.jpg"
            frames.save_thumb(img, video.sidecars / rel)
            rows.append((rel, video.id, idx))
        # Re-segmenting can leave fewer clips: drop thumbnails of clips that are gone.
        keep = {Path(rel).name for rel, _, _ in rows}
        for old in (video.sidecars / "thumbs").glob("*.jpg"):
            if old.name not in keep:
                old.unlink()
        con.executemany("UPDATE clips SET thumb_path=? WHERE video_id=? AND idx=?", rows)
        log.debug("thumbs %s: %d", video.path.name, len(rows))


class EmbedStage(Stage):
    """One vector per clip from its frames, transcript and OCR text.

    Writes `embed.npy` (float16, one row per clip index) and `embed.json`, and the
    `clip_vec` rows. Does not use captions. The version includes a hash of the
    model and preprocessing settings, so changing them re-embeds on back-fill.
    """

    name = "embed"
    version = f"1-{embed.settings_hash()}"
    backfillable = True
    needs = ("probe", "transcribe", "segment", "ocr")

    def __init__(self, model_factory=None):
        self._factory = model_factory
        self.model = None

    def load(self) -> None:
        self.model = (self._factory or embed.load_model)()

    def unload(self) -> None:
        self.model = None
        _free_gpu()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        fps = con.execute("SELECT fps FROM videos WHERE id=?", (video.id,)).fetchone()[0]
        rows = con.execute(
            "SELECT id, idx, start_s, end_s, transcript, ocr_text FROM clips "
            "WHERE video_id=? ORDER BY idx", (video.id,)).fetchall()
        vectors, info = [], {}
        for r in rows:
            vec, n, shortened = embed.embed_clip(
                self.model, video.path, r["start_s"], r["end_s"], fps,
                embed.fused_text(r["transcript"], r["ocr_text"]))
            vectors.append(vec)
            info[str(r["idx"])] = {"frames": n, "text_shortened": shortened}
        arr = np.stack(vectors).astype(np.float16)
        # Store what the sidecar holds, so a rebuild from it gives identical results.
        embed.store_vectors(con, [r["id"] for r in rows], arr.astype(np.float32))
        np.save(video.sidecars / "embed.npy", arr)
        revision = getattr(self.model, "revision", None)
        write_json(video.sidecars / "embed.json", {
            "version": self.version, "model": embed.MODEL, "revision": revision,
            "dims": embed.DIMS, "settings": embed.settings(), "clips": info,
        })
        embed.save_meta(con, revision)
        log.debug("embed %s: %d clip(s)", video.path.name, len(rows))


class AudioStage(Stage):
    """Audio notes per clip (language, speech rate, loudness, sound tags); writes `audio.json`.

    Cheap and nothing depends on it yet: it is not part of `pipeline_version`, and no other
    stage lists it in `needs`, so redoing it never redoes embeddings or captions. Back-fill
    with `videosearch audio`.
    """

    name = "audio"
    version = "3"  # 3: singing vs speech, no rate for short speech, higher threshold for rare tags
    backfillable = True
    in_version = False
    needs = ("probe", "transcribe", "segment")

    def __init__(self, tagger_factory=None):
        self._factory = tagger_factory
        self.tagger = None

    def load(self) -> None:
        self.tagger = (self._factory or audio.load_tagger)()

    def unload(self) -> None:
        self.tagger = None
        _free_gpu()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        row = con.execute("SELECT acodec, speech_lang FROM videos WHERE id=?", (video.id,)).fetchone()
        transcript_path = video.sidecars / "transcript.json"
        transcript = read_json(transcript_path) if transcript_path.exists() else {}
        samples = transcribe.extract_audio(video.path) if row["acodec"] else None
        clips = {}
        for idx, start, end in _clips(con, video.id):
            part = None
            if samples is not None:
                sr = audio.SAMPLE_RATE
                part = samples[int(start * sr):int(end * sr)]
            clips[str(idx)] = audio.analyse_clip(self.tagger, part, transcript, row["speech_lang"],
                                                 start, end)
        write_json(video.sidecars / "audio.json", {
            "version": self.version, "tagger": audio.TAGGER_MODEL, "no_audio": samples is None,
            "speech_lang": row["speech_lang"], "tag_threshold": audio.TAG_THRESHOLD,
            "rare_threshold": audio.RARE_THRESHOLD,
            "clips": clips,
        })
        log.debug("audio %s: %d clip(s)", video.path.name, len(clips))


class CaptionStage(Stage):
    """Visual caption per clip; writes `captions.json` and `clips.caption`."""

    name = "caption"
    version = "1"
    optional = True
    needs = ("segment",)  # no other stage uses captions, so they never trigger a re-embed

    def __init__(self, model_factory=None):
        self._factory = model_factory
        self.model = None

    def load(self) -> None:
        self.model = (self._factory or caption.load_model)()

    def unload(self) -> None:
        self.model = None
        _free_gpu()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        captions = {
            str(idx): caption.caption_clip(self.model, video.path, start, end)
            for idx, start, end in _clips(con, video.id)
        }
        write_json(video.sidecars / "captions.json", {
            "version": self.version, "model": caption.MODEL, "frames": caption.FRAMES,
            "frame_max_side": caption.FRAME_MAX_SIDE, "prompt": caption.PROMPT,
            "clips": captions,
        })
        con.executemany(
            "UPDATE clips SET caption=? WHERE video_id=? AND idx=?",
            [(text, video.id, int(idx)) for idx, text in captions.items()],
        )
        log.debug("caption %s: %d clip(s)", video.path.name, len(captions))


def default_stages() -> list[Stage]:
    # Transcribe runs before segmentation: long files are split at sentence ends.
    # OCR, thumbnails, embeddings and captions work per clip, so they run after segmentation.
    return [ProbeStage(), TranscribeStage(), SegmentStage(), OcrStage(), ThumbStage(),
            AudioStage(), EmbedStage(), CaptionStage()]


def pipeline_version(stages: list[Stage]) -> str:
    spec = ";".join(f"{s.name}={s.version}" for s in stages if s.in_version and not s.optional)
    return hashlib.sha256(spec.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- stopping

class StopSignal:
    """When to stop a run early: a deadline (epoch seconds) and/or a stop request."""

    def __init__(self, deadline: float | None = None, clock=time.time):
        self.deadline = deadline
        self.requested = False  # set by the first Ctrl-C
        self._clock = clock

    def reason(self) -> str | None:
        if self.requested:
            return "interrupted"
        if self.deadline is not None and self._clock() >= self.deadline:
            return "time limit"
        return None


# --------------------------------------------------------------------------- results

@dataclass
class IngestResult:
    job_id: int
    new: int = 0
    resumed: int = 0
    duplicates: int = 0
    done: int = 0
    failed: int = 0
    waiting: int = 0          # modified too recently (still copying)
    changed: int = 0          # changed while being hashed
    left_for_next_run: int = 0
    unfinished: int = 0       # stopped part-way; stays in the inbox and resumes
    stopped: str | None = None  # why the run stopped early ("time limit", "interrupted")
    failures: list[str] = field(default_factory=list)

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("job_id", "failures")}


@dataclass
class BackfillResult:
    job_id: int
    done: int = 0
    failed: int = 0
    missing: int = 0          # library file not found (moved or deleted)
    left_for_next_run: int = 0
    stopped: str | None = None
    failures: list[str] = field(default_factory=list)

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("job_id", "failures")}


# --------------------------------------------------------------------------- runner

def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Ingest:
    def __init__(self, cfg: Config, con: sqlite3.Connection, stages: list[Stage] | None = None,
                 skip_optional: bool = False, stop: StopSignal | None = None,
                 progress: Callable[[dict], None] | None = None):
        self.cfg = cfg
        self.con = con
        self.stages = default_stages() if stages is None else stages
        self.skip_optional = skip_optional  # e.g. --skip-captions
        self.stop = stop or StopSignal()
        self.progress = progress  # called with {stage, done, total, file} as the run advances
        self.version = pipeline_version(self.stages)

    def _report(self, stage: str, done: int, total: int, file: str | None = None) -> None:
        """Tell the progress callback (if any) where the run is; its errors never stop a run."""
        if self.progress is None:
            return
        try:
            self.progress({"stage": stage, "done": done, "total": total, "file": file})
        except Exception:
            log.debug("progress callback failed", exc_info=True)

    def _stopping(self, result: IngestResult | BackfillResult) -> bool:
        """True once the run should stop; logs the reason the first time."""
        if result.stopped is None:
            result.stopped = self.stop.reason()
            if result.stopped:
                log.warning("stopping (%s): finished files are kept, the rest resume on the "
                            "next run", result.stopped)
        return result.stopped is not None

    def _start_job(self, kind: str, limit: int | None) -> int:
        until = None
        if self.stop.deadline is not None:
            until = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.stop.deadline))
        return self.con.execute(
            "INSERT INTO jobs(kind, limit_files, until_time) VALUES (?, ?, ?)", (kind, limit, until)
        ).lastrowid

    # -- registration -------------------------------------------------------

    def _sidecars(self, sha: str) -> Path:
        return self.cfg.folders.sidecars / sha

    def _register(self, path: Path, result: IngestResult) -> Video | None:
        """Hash a ready inbox file and decide: new, resume, retry or duplicate."""
        st = path.stat()
        sha = sha256_file(path)
        st2 = path.stat()
        if (st.st_size, st.st_mtime) != (st2.st_size, st2.st_mtime):
            log.info("skip %s: changed while hashing", path.name)
            result.changed += 1
            return None

        con = self.con
        original = con.execute(
            "SELECT id, path, status FROM videos "
            "WHERE sha256=? AND duplicate_of IS NULL AND status IN ('processing', 'done') "
            "ORDER BY id LIMIT 1",
            (sha,),
        ).fetchone()

        if original is not None:
            same_file = original["path"] == str(path)
            renamed = original["status"] == "processing" and not Path(original["path"]).exists()
            if same_file or renamed:
                if renamed:
                    con.execute(
                        "UPDATE videos SET path=?, orig_name=? WHERE id=?",
                        (str(path), path.name, original["id"]),
                    )
                log.info("resume %s", path.name)
                result.resumed += 1
                return Video(original["id"], path, sha, self._sidecars(sha))
            self._record_duplicate(path, sha, st, original["id"])
            result.duplicates += 1
            return None

        failed = con.execute(
            "SELECT id FROM videos WHERE sha256=? AND status='failed' ORDER BY id LIMIT 1", (sha,)
        ).fetchone()
        con.execute("BEGIN")
        if failed is not None:
            # The user put a previously failed file back: retry from scratch.
            vid = failed["id"]
            con.execute("DELETE FROM video_stages WHERE video_id=?", (vid,))
            con.execute(
                "UPDATE videos SET path=?, orig_name=?, size=?, mtime=?, status='processing', "
                "error=NULL WHERE id=?",
                (str(path), path.name, st.st_size, st.st_mtime, vid),
            )
            log.info("retry %s", path.name)
        else:
            vid = con.execute(
                "INSERT INTO videos(sha256, path, orig_name, size, mtime, status) "
                "VALUES (?, ?, ?, ?, ?, 'processing')",
                (sha, str(path), path.name, st.st_size, st.st_mtime),
            ).lastrowid
            log.info("new %s", path.name)
        con.execute("COMMIT")
        result.new += 1
        return Video(vid, path, sha, self._sidecars(sha))

    def _record_duplicate(self, path: Path, sha: str, st: os.stat_result, original_id: int) -> None:
        dest = unique_destination(self.cfg.folders.library, path.name)
        con = self.con
        con.execute("BEGIN")
        try:
            con.execute(
                "INSERT INTO videos(sha256, path, orig_name, size, mtime, status, duplicate_of, "
                "ingested_at) VALUES (?, ?, ?, ?, ?, 'duplicate', ?, ?)",
                (sha, str(dest), path.name, st.st_size, st.st_mtime, original_id, _utc_now()),
            )
            self._move(path, dest)
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
        log.info("duplicate %s -> %s (of video %d)", path.name, dest.name, original_id)

    # -- moving files -------------------------------------------------------

    @staticmethod
    def _move(src: Path, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():  # never overwrite
            raise FileExistsError(dest)
        os.rename(src, dest)

    def _finish(self, video: Video) -> None:
        dest = unique_destination(self.cfg.folders.library, video.path.name)
        con = self.con
        con.execute("BEGIN")
        try:
            con.execute(
                "UPDATE videos SET path=?, status='done', ingested_at=?, pipeline_version=? "
                "WHERE id=?",
                (str(dest), _utc_now(), self.version, video.id),
            )
            self._move(video.path, dest)
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
        log.info("done %s -> library/%s", video.path.name, dest.name)

    def _fail(self, video: Video | None, path: Path, stage: str, err: BaseException) -> None:
        detail = "".join(traceback.format_exception(err)).rstrip()
        summary = f"{stage}: {type(err).__name__}: {err}"
        log.error("failed %s at %s", path.name, summary)
        try:
            dest = move_unique(path, self.cfg.folders.failed)
        except OSError as move_err:
            log.error("could not move %s to _failed: %s", path.name, move_err)
            dest = path
        else:
            dest.with_name(dest.name + ".log").write_text(
                f"file:  {path.name}\nstage: {stage}\ntime:  {_utc_now()}\n\n{detail}\n",
                encoding="utf-8",
            )
        if video is not None:
            self.con.execute(
                "UPDATE videos SET path=?, status='failed', error=? WHERE id=?",
                (str(dest), summary, video.id),
            )

    # -- main loop ----------------------------------------------------------

    def _stage_done(self, video: Video, stage: Stage) -> bool:
        row = self.con.execute(
            "SELECT version FROM video_stages WHERE video_id=? AND stage=?", (video.id, stage.name)
        ).fetchone()
        return row is not None and row["version"] == stage.version

    def _run_stage(self, stage: Stage, video: Video) -> Exception | None:
        """Run one stage on one video in a transaction; return the error, if any."""
        con = self.con
        # Later stages build on this one's output, so redoing it redoes them.
        pos = [s.name for s in self.stages].index(stage.name)
        later = [s.name for s in self.stages[pos + 1:]
                 if s.needs is None or stage.name in s.needs]
        video.sidecars.mkdir(parents=True, exist_ok=True)
        con.execute("BEGIN")
        try:
            stage.run(con, video)
            con.execute(
                "INSERT OR REPLACE INTO video_stages(video_id, stage, version) VALUES (?, ?, ?)",
                (video.id, stage.name, stage.version),
            )
            con.executemany(
                "DELETE FROM video_stages WHERE video_id=? AND stage=?",
                [(video.id, name) for name in later],
            )
            con.execute("COMMIT")
        except Exception as e:
            con.execute("ROLLBACK")
            return e
        return None

    def run(self, limit: int | None = None, now: float | None = None) -> IngestResult:
        con = self.con
        job_id = self._start_job("ingest", limit)
        result = IngestResult(job_id)
        status, error = "failed", None
        try:
            scan = scan_inbox(self.cfg.folders.inbox, self.cfg.ingest.stable_seconds, now)
            result.waiting = len(scan.waiting)
            ready = scan.ready
            if limit:
                result.left_for_next_run = max(0, len(ready) - limit)
                ready = ready[:limit]

            batch: list[Video] = []
            self._report("register", 0, len(ready))
            for i, path in enumerate(ready):
                self._report("register", i, len(ready), path.name)
                if self._stopping(result):
                    result.left_for_next_run += len(ready) - i
                    break
                try:
                    video = self._register(path, result)
                except Exception as e:  # unreadable file, etc.
                    if con.in_transaction:
                        con.execute("ROLLBACK")
                    self._fail(None, path, "register", e)
                    result.failed += 1
                    result.failures.append(path.name)
                    continue
                if video is not None:
                    batch.append(video)
            self._report("register", len(ready), len(ready))

            active = [s for s in self.stages if not (s.optional and self.skip_optional)]
            for stage in active:
                if self._stopping(result):
                    break
                todo = [v for v in batch if not self._stage_done(v, stage)]
                if not todo:
                    continue
                log.info("stage %s: %d file(s)", stage.name, len(todo))
                self._report(stage.name, 0, len(todo))
                stage.load()
                try:
                    for i, video in enumerate(todo):
                        if self._stopping(result):
                            break
                        self._report(stage.name, i, len(todo), video.path.name)
                        err = self._run_stage(stage, video)
                        if err is not None:
                            self._fail(video, video.path, stage.name, err)
                            result.failed += 1
                            result.failures.append(video.path.name)
                            batch.remove(video)
                    self._report(stage.name, len(todo), len(todo))
                finally:
                    stage.unload()

            for video in batch:
                if not all(self._stage_done(video, s) for s in active):  # stopped part-way
                    result.unfinished += 1
                    log.info("unfinished %s: stays in the inbox", video.path.name)
                    continue
                try:
                    self._finish(video)
                    result.done += 1
                except Exception as e:
                    self._fail(video, video.path, "move", e)
                    result.failed += 1
                    result.failures.append(video.path.name)

            status, error = ("stopped" if result.stopped else "done"), None
        except BaseException as e:
            status, error = ("stopped" if isinstance(e, KeyboardInterrupt) else "failed"), repr(e)
            raise
        finally:
            if con.in_transaction:
                con.execute("ROLLBACK")
            con.execute(
                "UPDATE jobs SET finished_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), status=?, "
                "counts=?, error=? WHERE id=?",
                (status, json.dumps(result.counts()), error, job_id),
            )
        return result

    # -- back-fill ----------------------------------------------------------

    def pending(self, stage: Stage) -> list[Video]:
        """Library videos (done, not duplicates) that lack `stage` at its current version."""
        rows = self.con.execute(
            "SELECT v.id, v.path, v.sha256 FROM videos v "
            "LEFT JOIN video_stages s ON s.video_id=v.id AND s.stage=? AND s.version=? "
            "WHERE v.status='done' AND v.duplicate_of IS NULL AND s.video_id IS NULL "
            "ORDER BY v.id",
            (stage.name, stage.version),
        ).fetchall()
        return [Video(r["id"], Path(r["path"]), r["sha256"], self._sidecars(r["sha256"]))
                for r in rows]

    def backfill(self, stage_name: str, limit: int | None = None) -> BackfillResult:
        """Run a skipped optional stage (or embedding) on files already in the library.

        Files stay where they are; a failure is logged and the file is tried
        again on the next back-fill.
        """
        stage = next(s for s in self.stages if s.name == stage_name)
        if not (stage.optional or stage.backfillable):
            raise ValueError(f"stage {stage_name} cannot be back-filled")
        con = self.con
        job_id = self._start_job(stage_name, limit)
        result = BackfillResult(job_id)
        status, error = "failed", None
        try:
            todo = self.pending(stage)
            if limit:
                result.left_for_next_run = max(0, len(todo) - limit)
                todo = todo[:limit]
            present = []
            for video in todo:
                if video.path.exists():
                    present.append(video)
                else:
                    log.warning("%s: missing from the library: %s", stage_name, video.path)
                    result.missing += 1
            if present and self._stopping(result):
                result.left_for_next_run += len(present)
            elif present:
                log.info("stage %s: %d file(s)", stage.name, len(present))
                self._report(stage.name, 0, len(present))
                stage.load()
                try:
                    for i, video in enumerate(present):
                        if self._stopping(result):
                            result.left_for_next_run += len(present) - i
                            break
                        self._report(stage.name, i, len(present), video.path.name)
                        err = self._run_stage(stage, video)
                        if err is None:
                            result.done += 1
                            continue
                        log.error("%s failed for %s: %s: %s", stage_name, video.path.name,
                                  type(err).__name__, err)
                        log.debug("".join(traceback.format_exception(err)).rstrip())
                        result.failed += 1
                        result.failures.append(video.path.name)
                    self._report(stage.name, len(present), len(present))
                finally:
                    stage.unload()
            status = "stopped" if result.stopped else "done"
        except BaseException as e:
            status, error = ("stopped" if isinstance(e, KeyboardInterrupt) else "failed"), repr(e)
            raise
        finally:
            if con.in_transaction:
                con.execute("ROLLBACK")
            con.execute(
                "UPDATE jobs SET finished_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), status=?, "
                "counts=?, error=? WHERE id=?",
                (status, json.dumps(result.counts()), error, job_id),
            )
        return result
