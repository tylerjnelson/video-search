"""Ingest runner: register inbox files, run stages, move files out of the inbox.

A run is stage-major: every stage processes the whole batch before the next
stage starts, so each model is loaded once per batch. Each finished stage is
recorded in `video_stages`, so an interrupted run resumes where it stopped.
Files stay in the inbox until every stage is done, then move to the library;
a file whose stage fails moves to `<inbox>/_failed/` with a `.log` next to it.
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

from . import db, ocr, segment, transcribe
from .config import Config
from .fsutil import move_unique, read_json, sha256_file, unique_destination, write_json
from .inbox import scan_inbox
from .probe import as_dict, probe

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- stages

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
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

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
    version = "1"

    def __init__(self, reader_factory=None):
        self._factory = reader_factory
        self.reader = None

    def load(self) -> None:
        self.reader = (self._factory or ocr.Reader)()

    def unload(self) -> None:
        self.reader = None

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        clips = [tuple(r) for r in con.execute(
            "SELECT idx, start_s, end_s FROM clips WHERE video_id=? ORDER BY idx", (video.id,))]
        result = ocr.ocr_video(self.reader, video.path, clips)
        write_json(video.sidecars / "ocr.json", {"version": self.version, **result})
        con.executemany(
            "UPDATE clips SET ocr_text=? WHERE video_id=? AND idx=?",
            [(text, video.id, int(idx)) for idx, text in result["clip_text"].items()],
        )
        con.execute("UPDATE videos SET text_lang=? WHERE id=?", (result["language"], video.id))
        log.debug("ocr %s: %d frame(s), language %s %.2f, scripts %s", video.path.name,
                  len(result["frames"]), result["language"], result["language_prob"],
                  result["scripts"] or "-")


def default_stages() -> list[Stage]:
    # Transcribe runs before segmentation: long files are split at sentence ends.
    # OCR reads keyframes per clip, so it runs after segmentation.
    return [ProbeStage(), TranscribeStage(), SegmentStage(), OcrStage()]


def pipeline_version(stages: list[Stage]) -> str:
    spec = ";".join(f"{s.name}={s.version}" for s in stages)
    return hashlib.sha256(spec.encode()).hexdigest()[:12]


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
    failures: list[str] = field(default_factory=list)

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("job_id", "failures")}


# --------------------------------------------------------------------------- runner

def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Ingest:
    def __init__(self, cfg: Config, con: sqlite3.Connection, stages: list[Stage] | None = None):
        self.cfg = cfg
        self.con = con
        self.stages = default_stages() if stages is None else stages
        self.version = pipeline_version(self.stages)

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

    def run(self, limit: int | None = None, now: float | None = None) -> IngestResult:
        con = self.con
        job_id = con.execute(
            "INSERT INTO jobs(kind, limit_files) VALUES ('ingest', ?)", (limit,)
        ).lastrowid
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
            for path in ready:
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

            for pos, stage in enumerate(self.stages):
                # Later stages build on this one's output, so redoing it redoes them.
                later = [s.name for s in self.stages[pos + 1:]]
                todo = [v for v in batch if not self._stage_done(v, stage)]
                if not todo:
                    continue
                log.info("stage %s: %d file(s)", stage.name, len(todo))
                stage.load()
                try:
                    for video in todo:
                        video.sidecars.mkdir(parents=True, exist_ok=True)
                        con.execute("BEGIN")
                        try:
                            stage.run(con, video)
                            con.execute(
                                "INSERT OR REPLACE INTO video_stages(video_id, stage, version) "
                                "VALUES (?, ?, ?)",
                                (video.id, stage.name, stage.version),
                            )
                            con.executemany(
                                "DELETE FROM video_stages WHERE video_id=? AND stage=?",
                                [(video.id, name) for name in later],
                            )
                            con.execute("COMMIT")
                        except Exception as e:
                            con.execute("ROLLBACK")
                            self._fail(video, video.path, stage.name, e)
                            result.failed += 1
                            result.failures.append(video.path.name)
                            batch.remove(video)
                finally:
                    stage.unload()

            for video in batch:
                try:
                    self._finish(video)
                    result.done += 1
                except Exception as e:
                    self._fail(video, video.path, "move", e)
                    result.failed += 1
                    result.failures.append(video.path.name)

            status, error = "done", None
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
