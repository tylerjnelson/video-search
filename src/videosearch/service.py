"""The local service: search API, ingest jobs, media streaming and "open" actions.

One process owns the search index and runs at most one job at a time (ingest or a
back-fill) in a background thread with its own database connection. While a job runs,
queries embed on the CPU so they do not compete with the job's models for the GPU; the
query model goes back to the GPU when the job ends. A file lock in the data folder
(`joblock`) is shared with the CLI commands, so a command-line run and a web-started run
cannot overlap.

Security: the service is meant to listen on loopback only (`videosearch serve` refuses
anything else). Because any web page open in the user's browser can still send requests to
localhost, requests whose `Host` is not our own loopback name and port are refused
(DNS rebinding), and so are state-changing requests whose `Origin` is not our own (cross-site
requests). The "open" endpoints take database ids only; paths and commands never come from
the client.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import threading
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, field_validator

from . import db
from .cli import parse_until
from .config import Config
from .inbox import failed_count, scan_inbox, video_files
from .ingest import Ingest, StopSignal, out_of_date
from .joblock import JobBusy, JobLock
from .preview import preview_path
from . import audio, confirmed as confmod, groups, manage, neardup, notes as notemod, tags as tagmod
from .rescan import rescan
from .search import RRF_K, Searcher
from .winopen import Launcher, LaunchError, display_path

log = logging.getLogger(__name__)

# The system mime tables may not know the manifest type; browsers check it.
mimetypes.add_type("application/manifest+json", ".webmanifest")

WEB_DIR = Path(__file__).parent / "web"
LOOPBACK_NAMES = ("localhost", "127.0.0.1", "[::1]")
MAX_START_SECONDS = 10_000_000
# Fixed, so the type does not depend on the system's mime tables (browsers decide on it).
VIDEO_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm",
               ".mkv": "video/x-matroska", ".mov": "video/quicktime", ".avi": "video/x-msvideo",
               ".wmv": "video/x-ms-wmv", ".gif": "image/gif"}


# --------------------------------------------------------------------------- jobs

IngestFactory = Callable[..., Ingest]


def default_ingest_factory(cfg: Config, con, stop: StopSignal,
                           progress: Callable[[dict], None]) -> Ingest:
    return Ingest(cfg, con, stop=stop, progress=progress)


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


PAUSED_FILE = "paused.json"
# Database-only jobs take no stop request; they run to the end (seconds, not hours).
UNSTOPPABLE = ("rescan", "neardup", "regroup")


class JobManager:
    """Runs one ingest or back-fill job at a time in a background thread.

    Pause (the button in the page's top bar) stops the running job at the next point where its
    progress is saved (after the current step of the current file), frees every model, and
    records the job in `paused.json` in the data folder when work was left, so Resume can start
    it again after a restart too. Finished steps are never repeated."""

    warm_after_jobs = True   # load the query model again in the background when a job ends

    def __init__(self, cfg: Config, searcher: Searcher,
                 ingest_factory: IngestFactory = default_ingest_factory):
        self.cfg = cfg
        self.searcher = searcher
        self.factory = ingest_factory
        self.home_device = searcher.device       # where queries run when no job is active
        self._lock = threading.Lock()
        self._job: dict | None = None            # the running job
        self._last: dict | None = None           # the last finished job of this process
        self._stop: StopSignal | None = None
        self._file_lock: JobLock | None = None
        self._thread: threading.Thread | None = None
        self._pausing = False                    # Pause was pressed while the job runs

    # ---- state

    def current(self) -> dict:
        with self._lock:
            job = self._job or self._last
            return {"running": self._job is not None, "job": dict(job) if job else None,
                    "paused": self.paused()}

    @property
    def _paused_path(self) -> Path:
        return self.cfg.folders.data / PAUSED_FILE

    def paused(self) -> dict | None:
        """The paused job waiting for Resume, if any."""
        try:
            rec = json.loads(self._paused_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return rec if isinstance(rec, dict) and isinstance(rec.get("kind"), str) else None

    def _forget_paused(self, kind: str | None = None) -> None:
        rec = self.paused()
        if rec is not None and (kind is None or rec["kind"] == kind):
            self._paused_path.unlink(missing_ok=True)

    def running(self) -> bool:
        with self._lock:
            return self._job is not None

    def external_busy(self) -> bool:
        """A job from another process (the CLI) holds the lock."""
        with self._lock:
            if self._job is not None:
                return False
        return JobLock(self.cfg.folders.data).held_elsewhere()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the running job (tests, shutdown); True if none is left."""
        t = self._thread
        if t is not None:
            t.join(timeout)
        return not self.running()

    # ---- control

    def start(self, kind: str, *, limit: int | None, until: float | None = None,
              full: bool = False) -> dict:
        """Start `kind` ("ingest", "upgrade", "rescan", "neardup", "regroup", "embed", "caption", "subjects", "actions", "characters", "names", "audio", "translate" or "transcribe"); raises `JobBusy`."""
        with self._lock:
            if self._job is not None:
                raise JobBusy(f"a {self._job['kind']} job is already running")
            file_lock = JobLock(self.cfg.folders.data)
            file_lock.acquire(kind)                       # JobBusy if the CLI holds it
            try:
                if kind not in ("rescan", "neardup", "regroup"):
                    self.searcher.set_device("cpu")       # free the GPU for the job's models
                stop = StopSignal(deadline=until)
                job = {"kind": kind, "stage": None, "files_done": 0, "files_total": 0,
                       "current_file": None, "started": _iso(time.time()), "job_id": None,
                       "status": "running", "stopping": False, "pausing": False, "limit": limit,
                       "until": _iso(until) if until else None,
                       "counts": None, "failures": [], "error": None, "finished": None,
                       "report": None, "full": full}
                self._job, self._stop, self._file_lock = job, stop, file_lock
                self._pausing = False
                self._forget_paused(kind)             # this run picks up where it left off
                self._thread = threading.Thread(target=self._run, args=(job, stop), daemon=False,
                                                name=f"job-{kind}")
                self._thread.start()
            except BaseException:
                self._job = self._stop = self._file_lock = None
                file_lock.release()
                raise
            return dict(job)

    def stop(self) -> bool:
        """Ask the running job to stop after the current file (like the first Ctrl-C)."""
        with self._lock:
            if self._job is None or self._stop is None:
                return False
            self._stop.requested = True
            self._job["stopping"] = True
            return True

    def pause(self) -> dict:
        """Stop the running job at its next save point and free every model (now, and again
        when the job has stopped). Returns {"pausing": a job is stopping, "kind": ...}."""
        with self._lock:
            job = self._job
            if job is not None:
                self._pausing = True
                job["pausing"] = True
                if job["kind"] not in UNSTOPPABLE and self._stop is not None:
                    self._stop.requested = True
                    job["stopping"] = True
        self.searcher.unload()          # the query model, parked copy included
        return {"pausing": job is not None, "kind": job["kind"] if job else None}

    def resume(self) -> dict:
        """Start the paused job again; raises LookupError when there is none, `JobBusy` when
        a job runs."""
        rec = self.paused()
        if rec is None:
            raise LookupError("nothing is paused")
        return self.start(rec["kind"], limit=rec.get("limit"), full=bool(rec.get("full")))

    def _progress(self, job: dict, event: dict) -> None:
        with self._lock:
            job["stage"] = event["stage"]
            job["files_done"] = event["done"]
            job["files_total"] = event["total"]
            job["current_file"] = event.get("file")

    def _run(self, job: dict, stop: StopSignal) -> None:
        cfg = self.cfg
        status, counts, failures, error = "failed", None, [], None
        con = None
        try:
            con = db.connect(cfg.folders.db_path)
            def progress(ev):
                self._progress(job, ev)

            if job["kind"] == "rescan":      # database only; no models, no stages
                result = rescan(cfg, con, progress=progress)
                rep = result.report()       # shown on the page: Windows paths
                job["report"] = {
                    "moved": [{"from": display_path(m["from"]), "to": display_path(m["to"])}
                              for m in rep["moved"]],
                    **{k: [display_path(x) for x in rep[k]]
                       for k in ("missing", "new_duplicates", "unindexed")}}
                if result.rematched or result.new_duplicates or result.restored:
                    again = groups.update_quietly(cfg, con)     # after the user's moves are known
                    job["report"]["regrouped"] = again.moved if again is not None else 0
            elif job["kind"] == "neardup":   # database only, CPU only
                result = neardup.run(cfg, con, all_videos=job["full"], progress=progress)
                job["report"] = result.report()
            elif job["kind"] == "regroup":   # database and library folders, CPU only
                result = groups.run(cfg, con, progress=progress)
                job["report"] = _group_report(result.report())
            else:
                ing = self.factory(cfg, con, stop, progress)
                if job["kind"] == "ingest":
                    result = ing.run(limit=job["limit"])
                elif job["kind"] == "upgrade":
                    result = ing.upgrade(limit=job["limit"])
                else:
                    result = ing.backfill(job["kind"], limit=job["limit"])
            status = "stopped" if result.stopped else "done"
            counts, failures = result.counts(), list(result.failures)
            job["job_id"] = result.job_id
        except BaseException as e:  # the job thread must always clean up
            error = f"{type(e).__name__}: {e}"
            log.exception("%s job failed", job["kind"])
        finally:
            if con is not None:
                con.close()
            try:
                self.searcher.refresh()
            except Exception:
                log.exception("could not reload the search index after the job")
            try:
                self.searcher.set_device(self.home_device)
            except Exception:
                log.exception("could not switch the query model back to %s", self.home_device)
            with self._lock:
                paused = self._pausing
                if paused and status == "stopped":
                    status = "paused"
                    self._save_paused(job)
                job.update(status=status, counts=counts, failures=failures, error=error,
                           stage=None, current_file=None, finished=_iso(time.time()))
                self._last, self._job, self._stop = job, None, None
                self._pausing = False
                if self._file_lock is not None:
                    self._file_lock.release()
                    self._file_lock = None
            if paused:
                self.searcher.unload()      # a search during the job may have loaded it
                log.info("paused: the %s job is %s and every model is unloaded", job["kind"],
                         "saved for Resume" if status == "paused" else "finished")
            elif self.warm_after_jobs:
                # A cold load reads the multi-gigabyte model from disk (a minute or more on a
                # slow disk): do it now, not in the first search after the job.
                threading.Thread(target=self._warm, name="warm-query-model", daemon=True).start()

    def _save_paused(self, job: dict) -> None:
        rec = {"kind": job["kind"], "limit": job["limit"], "full": job["full"],
               "paused_at": _iso(time.time()), "stage": job["stage"],
               "files_done": job["files_done"], "files_total": job["files_total"]}
        try:
            self._paused_path.write_text(json.dumps(rec), encoding="utf-8")
        except OSError:
            log.exception("could not record the paused job")

    def _warm(self) -> None:
        try:
            if self.searcher.warm(self.home_device):
                self.searcher.last_used = time.time()   # idle time counts from here
                log.info("query model loaded again after the job")
        except Exception:
            log.exception("could not load the query model after the job")


def _group_report(rep: dict) -> dict:
    """A regroup report for the page: Windows paths."""
    return {**rep, "moves": [dict(m, path=display_path(m["path"])) for m in rep["moves"]]}


# --------------------------------------------------------------------------- request models

class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid")   # unknown fields (paths, commands) are errors
    limit: int | None = None
    until: str | None = None

    @field_validator("limit")
    @classmethod
    def _limit(cls, v):
        if v is not None and v < 0:
            raise ValueError("limit must be 0 (no limit) or more")
        return v

    @field_validator("until")
    @classmethod
    def _until(cls, v):
        if v in (None, ""):
            return None
        try:
            parse_until(v)
        except Exception as e:
            raise ValueError(str(e)) from None
        return v


class NearDupOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    all: bool = False


class TagsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tags: list[str] | str                       # a list, or one comma-separated string


class NotesBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    notes: str


class ConfirmBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    clip_id: int | None = None                  # the clip shown on the card (confirm only)


class BackfillOptions(_Options):
    stage: Literal["embed", "caption", "subjects", "actions", "characters", "names", "audio", "translate", "transcribe"]


# --------------------------------------------------------------------------- app

LOG_KEEP = 10000   # characters of a failure log sent to the page


def _failure_reason(text: str) -> str:
    """One line from a failure log: the exception line after the last traceback frame."""
    lines = [ln for ln in text.splitlines()]
    body = lines[lines.index("") + 1:] if "" in lines else lines
    body = [ln for ln in body if ln.strip()]
    last_frame = -1
    for i, ln in enumerate(body):
        if ln[:1].isspace():
            last_frame = i
    cand = [ln for ln in body[last_frame + 1:] if not ln.lstrip().startswith("^")]
    return (cand[0] if cand else (body[-1] if body else "")).strip()


def _parse_failure_log(text: str) -> dict:
    """Stage, time and one-line reason from a `_failed/<name>.log` (header, blank line, trace)."""
    head: dict[str, str] = {}
    for ln in text.splitlines():
        if not ln.strip():
            break
        key, sep, val = ln.partition(":")
        if sep and key in ("file", "stage", "time"):
            head[key] = val.strip()
    return {"stage": head.get("stage"), "time": head.get("time"), "reason": _failure_reason(text)}


def _one_line(text: str, limit: int = 300) -> str:
    line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    return line if len(line) <= limit else line[:limit - 1] + "\u2026"


def failed_items(cfg: Config, con) -> list[dict]:
    """Files sitting in `<inbox>/_failed`, each with why it failed.

    The file is the source of truth: a `failed` row whose file is no longer there was put back
    (or removed) and is not listed. A file with no row (registration failed before one existed)
    is listed from its `.log` alone. The id is a hash of the file name (names are unique there).
    """
    rows = {r["path"]: r for r in con.execute(
        "SELECT id, path, error FROM videos WHERE status='failed'")}
    out = []
    for f in video_files(cfg.folders.failed):
        log_text = ""
        try:
            log_text = f.with_name(f.name + ".log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
        info = _parse_failure_log(log_text) if log_text else {"stage": None, "time": None, "reason": ""}
        row = rows.get(str(f))
        stage, reason = info["stage"], info["reason"]
        if row is not None and row["error"]:
            # "<stage>: <ExceptionType>: <message>", as recorded by the ingest
            head, sep, rest = row["error"].partition(": ")
            if sep and " " not in head:
                stage = stage or head
                reason = _one_line(rest)
            else:
                reason = _one_line(row["error"])
        if len(log_text) > LOG_KEEP:
            log_text = log_text[:500] + "\n...\n" + log_text[-(LOG_KEEP - 504):]
        out.append({"id": hashlib.sha1(f.name.encode("utf-8", "replace")).hexdigest()[:16],
                    "file_name": f.name, "path": str(f), "windows_path": display_path(str(f)),
                    "video_id": row["id"] if row is not None else None,
                    "stage": stage, "failed_at": info["time"],
                    "reason": _one_line(reason) or "unknown (no failure log)",
                    "log": log_text or None, "_file": f})
    out.sort(key=lambda d: (d["failed_at"] or "", d["file_name"]), reverse=True)
    return out


def media_tag(sha256: str) -> str:
    """Content tag for media URLs (`?v=`): video ids can be reused when a library is re-indexed,
    so the URL changes with the file's content and a cached copy of another video is never used."""
    return sha256[:16]


def create_app(cfg: Config, *, searcher: Searcher | None = None, launcher: Launcher | None = None,
               ingest_factory: IngestFactory = default_ingest_factory,
               port: int | None = None, idle_check_seconds: float = 30.0,
               inbox_cache_seconds: float = 3.0) -> FastAPI:
    port = cfg.search.port if port is None else port
    searcher = searcher or Searcher.from_config(cfg)
    launcher = launcher or Launcher()
    jobs = JobManager(cfg, searcher, ingest_factory)
    allowed_hosts = {f"{name}:{port}" for name in LOOPBACK_NAMES}
    allowed_origins = {f"http://{h}" for h in allowed_hosts}
    inbox_cache: dict = {"at": -1e9, "value": None}

    def connect():
        return closing(db.connect(cfg.folders.db_path))

    async def idle_loop() -> None:
        minutes = cfg.search.idle_unload_minutes
        while minutes > 0:
            await asyncio.sleep(idle_check_seconds)
            try:
                if await asyncio.to_thread(searcher.unload_if_idle, minutes):
                    log.info("query model unloaded after %s idle minute(s)", minutes)
            except Exception:
                log.exception("idle unload failed")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(idle_loop())
        yield
        task.cancel()
        if jobs.stop():
            log.info("shutting down: the running job stops after the current file")

    app = FastAPI(title="video-search", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.jobs, app.state.searcher, app.state.launcher = jobs, searcher, launcher

    # ---- security

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.headers.get("host", "").lower() not in allowed_hosts:
            return JSONResponse({"detail": "bad Host header"}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin is not None and origin.lower() not in allowed_origins:
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            # Page assets: revalidate every time (ETag), so an update is picked up at once.
            response.headers.setdefault("cache-control", "no-cache")
        return response

    # ---- lookups

    def video_path(video_id: int) -> Path:
        with connect() as con:
            row = con.execute("SELECT path FROM videos WHERE id=?", (video_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown video")
        path = Path(row["path"])
        if not path.is_file():
            raise HTTPException(404, "the file is no longer at its recorded path")
        return path

    def launch(fn, *args) -> dict:
        try:
            fn(*args)
        except LaunchError as e:
            raise HTTPException(502, str(e)) from None
        return {"ok": True}

    # ---- search

    @app.get("/api/search")
    def api_search(q: str = "", n: int = Query(20, ge=1, le=100), lang: str | None = None,
                   all: bool = False):
        results = searcher.search(q, limit=n, lang=lang, all_matches=all)
        out = []
        for r in results:
            d = r.to_dict()
            d["thumbnail"] = f"/api/thumb/{r.clip_id}?v={media_tag(r.sha256)}" if r.thumbnail else None
            d["video_url"] = f"/api/video/{r.video_id}?v={media_tag(r.sha256)}"
            d["windows_path"] = display_path(d["path"])
            for dup in d["duplicates"] + d["possible_duplicates"]:
                dup["file_name"] = Path(dup["path"]).name
                dup["windows_path"] = display_path(dup["path"])
            out.append(d)
        timings = {k: round(v * 1000, 1) for k, v in searcher.timings.items()}
        return {"query": q, "lang": lang, "device": searcher.device, "timings_ms": timings,
                "all": all, "hidden": searcher.hidden,
                "weights": dict(searcher.weights), "rrf_k": RRF_K, "results": out}

    # ---- manual tags

    @app.get("/api/videos/{video_id}/tags")
    def api_tags(video_id: int):
        with connect() as con:
            tags = tagmod.get_tags(con, video_id)
        if tags is None:
            raise HTTPException(404, "unknown video")
        return {"video_id": video_id, "tags": tags}

    @app.put("/api/videos/{video_id}/tags")
    def api_set_tags(video_id: int, body: TagsBody):
        """Replace the video's tags; answers with the normalised list. Search sees them at once."""
        try:
            with connect() as con:
                tags = tagmod.set_tags(con, cfg.folders.sidecars, video_id, body.tags)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        if tags is None:
            raise HTTPException(404, "unknown video")
        return {"video_id": video_id, "tags": tags}

    # ---- manual notes

    @app.get("/api/videos/{video_id}/notes")
    def api_notes(video_id: int):
        with connect() as con:
            text = notemod.get_notes(con, video_id)
        if text is None:
            raise HTTPException(404, "unknown video")
        return {"video_id": video_id, "notes": text}

    @app.put("/api/videos/{video_id}/notes")
    def api_set_notes(video_id: int, body: NotesBody):
        """Replace the video's notes; answers with the normalised text. Search sees them at once
        (the piece vectors are made by the next search)."""
        try:
            with connect() as con:
                text = notemod.set_notes(con, cfg.folders.sidecars, video_id, body.notes)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        if text is None:
            raise HTTPException(404, "unknown video")
        return {"video_id": video_id, "notes": text}

    # ---- confirmed queries

    @app.get("/api/videos/{video_id}/confirmed")
    def api_confirmed(video_id: int):
        with connect() as con:
            items = confmod.list_confirmed(con, video_id)
        if items is None:
            raise HTTPException(404, "unknown video")
        return {"video_id": video_id, "queries": items}

    @app.post("/api/videos/{video_id}/confirm")
    def api_confirm(video_id: int, body: ConfirmBody):
        """Save a query as confirmed for the video ("this is the one"). The query's vector comes
        from the searcher (a recent search's, so normally no model call); when it cannot be
        embedded the vector is left empty and filled by a later search."""
        try:
            query = confmod.check_query(body.query)
            with connect() as con:
                if con.execute("SELECT 1 FROM videos WHERE id=?", (video_id,)).fetchone() is None:
                    raise HTTPException(404, "unknown video")
                try:
                    vec = searcher.query_vector(query)
                except Exception:  # noqa: BLE001
                    log.warning("could not embed a confirmed query", exc_info=True)
                    vec = None
                items = confmod.confirm(con, cfg.folders.sidecars, video_id, query,
                                        body.clip_id, vec)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {"video_id": video_id, "confirmed": True, "queries": items}

    @app.delete("/api/videos/{video_id}/confirm")
    def api_unconfirm(video_id: int, body: ConfirmBody | None = None, query: str | None = None):
        """Remove a confirmed query; give it as JSON {"query": ...} or as `?query=`."""
        text = body.query if body is not None else query
        if not text or not text.strip():
            raise HTTPException(422, "a query is needed")
        with connect() as con:
            items = confmod.unconfirm(con, cfg.folders.sidecars, video_id, text)
        if items is None:
            raise HTTPException(404, "unknown video")
        return {"video_id": video_id, "confirmed": False, "queries": items}

    @app.get("/api/languages")
    def api_languages():
        counts: dict[str, dict] = {}
        with connect() as con:
            for r in con.execute("SELECT speech_lang, text_lang FROM videos "
                                 "WHERE status='done' AND duplicate_of IS NULL AND missing=0"):
                for kind, value in (("speech", r["speech_lang"]), ("text", r["text_lang"])):
                    if value:
                        entry = counts.setdefault(value.lower(), {"lang": value.lower(), "speech": 0,
                                                                  "text": 0, "videos": 0})
                        entry[kind] += 1
                if (r["speech_lang"] or r["text_lang"]):
                    for value in {(r["speech_lang"] or "").lower(), (r["text_lang"] or "").lower()} - {""}:
                        counts[value]["videos"] += 1
        return {"languages": sorted(counts.values(), key=lambda e: (-e["videos"], e["lang"]))}

    @app.get("/api/duplicates")
    def api_duplicates():
        groups: dict[int, dict] = {}
        with connect() as con:
            for r in con.execute(
                    "SELECT d.id AS copy_id, d.missing AS copy_missing, "
                    "o.id AS orig_id, o.missing AS orig_missing "
                    "FROM videos d JOIN videos o ON o.id = d.duplicate_of ORDER BY o.id, d.id"):
                g = groups.setdefault(r["orig_id"], {
                    "original": dict(video_card(con, r["orig_id"]), missing=bool(r["orig_missing"])),
                    "copies": []})
                g["copies"].append(dict(video_card(con, r["copy_id"]),
                                        missing=bool(r["copy_missing"])))
        return {"groups": list(groups.values())}

    @app.get("/api/missing")
    def api_missing():
        """Videos the last rescan did not find (file gone), with what the index still knows."""
        out = []
        with connect() as con:
            for r in manage.missing_videos(con):
                out.append(dict(video_card(con, r["id"]),
                                kind="duplicate" if r["duplicate_of"] is not None else "original",
                                ingested_at=r["ingested_at"] or r["added_at"]))
        return {"videos": out, "count": len(out)}

    def forget_job(fn, *args) -> dict:
        """Run `fn` under the job lock (409 while a job runs), then reload the search index."""
        if jobs.running():
            raise HTTPException(409, f"a {jobs.current()['job']['kind']} job is already running")
        lock = JobLock(cfg.folders.data)
        try:
            lock.acquire("forget")
        except JobBusy as e:
            raise HTTPException(409, str(e)) from None
        try:
            with connect() as con:
                result = fn(cfg, con, *args)
        except manage.ForgetError as e:
            raise HTTPException(e.status, str(e)) from None
        finally:
            lock.release()
        try:
            searcher.refresh()
        except Exception:
            log.exception("could not reload the search index after forgetting")
        return {"ok": True, "forgotten": len(result.forgotten), "skipped": len(result.skipped),
                "sidecars_removed": result.sidecars_removed}

    @app.post("/api/missing/forget_all")
    def api_missing_forget_all():
        """Remove every missing video from the index (never a file); see `manage`."""
        return forget_job(manage.forget_all)

    @app.post("/api/missing/{video_id}/forget")
    def api_missing_forget(video_id: int):
        return forget_job(manage.forget, video_id)

    @app.get("/api/neardup")
    def api_neardup():
        """Flagged near-duplicate pairs (both videos present and searchable), best score first."""
        pairs = []
        with connect() as con:
            for r in con.execute(
                    "SELECT n.id, n.score, n.found_at, n.video_a, n.video_b "
                    f"{neardup.VISIBLE_PAIRS} ORDER BY n.score DESC, n.id"):
                pairs.append({"id": r["id"], "score": r["score"], "found_at": r["found_at"],
                              "videos": [video_card(con, r["video_a"]), video_card(con, r["video_b"])]})
            dismissed = con.execute(
                "SELECT COUNT(*) FROM near_duplicates WHERE status='dismissed'").fetchone()[0]
        return {"pairs": pairs, "dismissed": dismissed,
                "threshold": cfg.duplicates.near_threshold}

    def video_card(con, video_id: int) -> dict:
        # A duplicate record carries no probe data: its original's (same content) stand in.
        v = con.execute(
            "SELECT v.id, v.path, v.size, v.sha256, COALESCE(o.tags, v.tags) AS tags, COALESCE(o.notes, v.notes) AS notes, "
            "COALESCE(v.duration, o.duration) AS duration, "
            "COALESCE(v.width, o.width) AS width, COALESCE(v.height, o.height) AS height "
            "FROM videos v LEFT JOIN videos o ON o.id = v.duplicate_of WHERE v.id=?",
            (video_id,)).fetchone()
        # A duplicate record has no clips of its own: its original's (same content) stand in.
        clip = con.execute(
            "SELECT c.id, c.idx, c.thumb_path, cv.sha256 FROM clips c JOIN videos cv ON cv.id = c.video_id "
            "WHERE cv.sha256 = (SELECT sha256 FROM videos WHERE id=?) "
            "ORDER BY c.video_id, c.idx LIMIT 1", (video_id,)).fetchone()
        sound = ""
        if clip:
            try:
                sound = audio.load_notes(cfg.folders.sidecars / clip["sha256"]).get(clip["idx"], "")
            except (OSError, ValueError):
                pass
        return {"video_id": v["id"], "file_name": Path(v["path"]).name, "path": v["path"],
                "windows_path": display_path(v["path"]),
                "duration": v["duration"], "width": v["width"], "height": v["height"],
                "size": v["size"], "tags": tagmod.split_tags(v["tags"]), "notes": v["notes"] or "",
                "sound_notes": sound,
                "video_url": f"/api/video/{v['id']}?v={media_tag(v['sha256'])}",
                "thumbnail": (f"/api/thumb/{clip['id']}?v={media_tag(v['sha256'])}"
                              if clip and clip["thumb_path"] else None)}

    @app.post("/api/neardup/{pair_id}/dismiss")
    def api_neardup_dismiss(pair_id: int):
        """Mark a pair "not a duplicate": it stays dismissed on every later run."""
        with connect() as con:
            cur = con.execute("UPDATE near_duplicates SET status='dismissed' WHERE id=?", (pair_id,))
            if not cur.rowcount:
                raise HTTPException(404, "unknown pair")
        return {"ok": True, "id": pair_id}

    # ---- jobs

    def start_job(kind: str, limit: int | None, until: str | None, full: bool = False):
        until_ts = parse_until(until) if until else None
        try:
            job = jobs.start(kind, limit=limit or None, until=until_ts, full=full)
        except JobBusy as e:
            raise HTTPException(409, str(e)) from None
        return {"started": True, "job": job}

    @app.post("/api/ingest")
    def api_ingest(opts: _Options | None = None):
        opts = opts or _Options()
        limit = cfg.ingest.default_limit if opts.limit is None else opts.limit
        return start_job("ingest", limit, opts.until)

    @app.post("/api/upgrade")
    def api_upgrade(opts: _Options | None = None):
        """Run the out-of-date transcribe, translate, audio, caption and embed stages on library files."""
        opts = opts or _Options()
        return start_job("upgrade", opts.limit, opts.until)

    @app.post("/api/rescan")
    def api_rescan():
        """Re-match moved or renamed library files by hash and mark lost ones missing (database only)."""
        return start_job("rescan", None, None)

    @app.post("/api/neardup")
    def api_neardup_job(opts: NearDupOptions | None = None):
        """Flag possible duplicates (clip-vector similarity); `all` compares every video again."""
        return start_job("neardup", None, None, full=bool(opts and opts.all))

    @app.post("/api/regroup")
    def api_regroup():
        """Sort library videos into group folders (assign, move, name, split); see `groups`."""
        if not cfg.groups.enabled:
            raise HTTPException(409, "automatic grouping is turned off ([groups] enabled)")
        return start_job("regroup", None, None)

    @app.get("/api/failed")
    def api_failed():
        """Files in the `_failed` folder with the stage, time and reason each one failed."""
        with connect() as con:
            items = failed_items(cfg, con)
        for it in items:
            del it["_file"]
        return {"files": items, "count": len(items)}

    @app.post("/api/failed/{item_id}/explorer")
    def api_failed_explorer(item_id: str):
        with connect() as con:
            items = failed_items(cfg, con)
        for it in items:
            if it["id"] == item_id and it["_file"].is_file():
                return launch(launcher.show_in_explorer, str(it["_file"]))
        raise HTTPException(404, "that file is no longer in the failed folder")

    @app.get("/api/groups/moves")
    def api_group_moves(limit: int = Query(50, ge=1, le=500)):
        """The latest moves the program made between folders, newest first."""
        out = []
        with connect() as con:
            for r in con.execute(
                    "SELECT g.id, g.video_id, g.from_folder, g.to_folder, g.reason, g.moved_at, "
                    "v.path FROM group_moves g JOIN videos v ON v.id = g.video_id "
                    "ORDER BY g.id DESC LIMIT ?", (limit,)):
                out.append({"id": r["id"], "video_id": r["video_id"],
                            "file_name": Path(r["path"]).name,
                            "windows_path": display_path(r["path"]),
                            "from_folder": r["from_folder"], "to_folder": r["to_folder"],
                            "reason": r["reason"], "moved_at": r["moved_at"]})
        return {"moves": out, "enabled": cfg.groups.enabled}

    @app.get("/api/browse")
    def api_browse():
        """Every searchable library video, by group folder (named folders A-Z, unsorted last),
        with a thumbnail from the middle clip and the URL the page plays."""
        with connect() as con:
            thumbs: dict[int, list[int]] = {}
            for r in con.execute("SELECT id, video_id FROM clips WHERE thumb_path IS NOT NULL "
                                 "AND thumb_path != '' ORDER BY video_id, idx"):
                thumbs.setdefault(r["video_id"], []).append(r["id"])
            rows = con.execute("SELECT id, path, sha256, duration FROM videos WHERE status='done' "
                               "AND duplicate_of IS NULL AND missing=0").fetchall()
        by_folder: dict[str, list[dict]] = {}
        for r in rows:
            g = groups.group_of(cfg, r["path"])
            if g is None:
                continue
            tag = media_tag(r["sha256"])
            clip_ids = thumbs.get(r["id"])
            by_folder.setdefault(g, []).append({
                "video_id": r["id"], "file_name": Path(r["path"]).name,
                "duration": r["duration"],
                "video_url": f"/api/video/{r['id']}?v={tag}",
                "thumbnail": (f"/api/thumb/{clip_ids[len(clip_ids) // 2]}?v={tag}"
                              if clip_ids else None)})
        out = []
        for g in sorted(by_folder, key=lambda f: (f == "", f.casefold())):
            vids = sorted(by_folder[g], key=lambda v: v["file_name"].casefold())
            out.append({"folder": g, "videos": vids})
        return {"groups": out, "count": sum(len(g["videos"]) for g in out)}

    @app.post("/api/backfill")
    def api_backfill(opts: BackfillOptions):
        return start_job(opts.stage, opts.limit, opts.until)

    @app.post("/api/jobs/stop")
    def api_stop():
        if not jobs.stop():
            raise HTTPException(409, "no job is running")
        return {"stopping": True}

    @app.post("/api/pause")
    def api_pause():
        """Stop the running job where its progress is saved and unload every model."""
        return jobs.pause()

    @app.post("/api/resume")
    def api_resume():
        """Start the paused job again; finished steps are skipped."""
        try:
            job = jobs.resume()
        except LookupError as e:
            raise HTTPException(409, str(e)) from None
        except JobBusy as e:
            raise HTTPException(409, str(e)) from None
        return {"started": True, "job": job}

    @app.get("/api/jobs/current")
    def api_current():
        return jobs.current()

    @app.get("/api/jobs")
    def api_jobs(limit: int = Query(20, ge=1, le=200)):
        with connect() as con:
            rows = con.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["counts"] = json.loads(d["counts"]) if d["counts"] else None
            out.append(d)
        return {"jobs": out}

    # ---- status

    def inbox_state() -> dict:
        now = time.monotonic()
        if now - inbox_cache["at"] >= inbox_cache_seconds:
            scan = scan_inbox(cfg.folders.inbox, cfg.ingest.stable_seconds)
            inbox_cache.update(at=now, value={
                "ready": len(scan.ready), "waiting": len(scan.waiting),
                "failed": len(video_files(cfg.folders.failed))})
        return inbox_cache["value"]

    @app.get("/api/status")
    def api_status():
        with connect() as con:
            by_status = {r["status"]: r["n"] for r in con.execute(
                "SELECT status, COUNT(*) AS n FROM videos WHERE missing=0 GROUP BY status")}
            missing = con.execute("SELECT COUNT(*) FROM videos WHERE missing=1").fetchone()[0]
            failed = failed_count(con)
            possible = neardup.counts(con)[0]
            clips = con.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
            stale = out_of_date(con)
            embed_ids = stale.get("embed", [])
            clips_no_vec = 0
            for i in range(0, len(embed_ids), 500):
                part = embed_ids[i:i + 500]
                clips_no_vec += con.execute(
                    f"SELECT COUNT(*) FROM clips WHERE video_id IN ({','.join('?' * len(part))})",
                    part).fetchone()[0]
        every = set().union(*stale.values()) if stale else set()
        running = jobs.running()
        cur = jobs.current()["job"] if running else None
        return {
            "inbox": inbox_state(),
            "library": {"videos": by_status.get("done", 0), "duplicates": by_status.get("duplicate", 0),
                        "failed": failed, "missing": missing,
                        "possible_duplicates": possible, "clips": clips,
                        "searchable_clips": searcher.clip_count},
            "out_of_date": {"transcribe": {"videos": len(stale.get("transcribe", []))},
                            "translate": {"videos": len(stale.get("translate", []))},
                            "audio": {"videos": len(stale.get("audio", []))},
                            "caption": {"videos": len(stale.get("caption", []))},
                            "subjects": {"videos": len(stale.get("subjects", []))},
                            "actions": {"videos": len(stale.get("actions", []))},
                            "characters": {"videos": len(stale.get("characters", []))},
                            "names": {"videos": len(stale.get("names", []))},
                            "embed": {"videos": len(embed_ids), "clips": clips_no_vec},
                            "videos": len(every)},
            "model": {"loaded": searcher.loaded, "device": searcher.device},
            "job": {"running": running, "kind": cur["kind"] if cur else None,
                    "stage": cur["stage"] if cur else None, "external": jobs.external_busy()},
        }

    # ---- media

    @app.get("/api/thumb/{clip_id}")
    def api_thumb(clip_id: int):
        with connect() as con:
            row = con.execute("SELECT c.thumb_path, v.sha256 FROM clips c JOIN videos v "
                              "ON v.id=c.video_id WHERE c.id=?", (clip_id,)).fetchone()
        if row is None or not row["thumb_path"]:
            raise HTTPException(404, "no thumbnail")
        root = cfg.folders.sidecars.resolve()
        path = (root / row["sha256"] / row["thumb_path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "no thumbnail")
        return FileResponse(path, media_type="image/jpeg",
                            headers={"Cache-Control": "private, max-age=3600"})

    @app.api_route("/api/video/{video_id}", methods=["GET", "HEAD"])
    def api_video(video_id: int):
        path = video_path(video_id)
        # A video whose picture size changes has a fixed-size copy for the page (preview.py).
        with connect() as con:
            row = con.execute("SELECT sha256 FROM videos WHERE id=?", (video_id,)).fetchone()
        if row is not None:
            root = cfg.folders.sidecars.resolve()
            copy = preview_path(root / row["sha256"]).resolve()
            if copy.is_relative_to(root) and copy.is_file():
                return FileResponse(copy, media_type="video/mp4",
                                    headers={"Cache-Control": "private, no-cache"})
        ctype = VIDEO_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] \
            or "application/octet-stream"
        # no-cache: the browser may keep a copy but must revalidate it (ETag) before use, so a
        # re-indexed library can never replay another video under a reused id.
        return FileResponse(path, media_type=ctype,   # Starlette answers Range with 206
                            headers={"Cache-Control": "private, no-cache"})

    @app.get("/api/path/{video_id}")
    def api_path(video_id: int):
        with connect() as con:
            row = con.execute("SELECT path FROM videos WHERE id=?", (video_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown video")
        try:
            win = launcher.windows_path(row["path"])
        except LaunchError:
            win = None
        return {"path": row["path"], "windows_path": win, "exists": Path(row["path"]).is_file()}

    # ---- open actions (ids only)

    @app.post("/api/open/{video_id}")
    def api_open(video_id: int):
        path = video_path(video_id)
        return launch(launcher.open_file, str(path), cfg.players.media_player)

    @app.post("/api/open_at/{clip_id}")
    def api_open_at(clip_id: int, t: float | None = Query(None, ge=0, le=MAX_START_SECONDS,
                                                          allow_inf_nan=False)):
        with connect() as con:
            row = con.execute("SELECT video_id, start_s FROM clips WHERE id=?",
                              (clip_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown clip")
        path = video_path(row["video_id"])
        vlc = cfg.players.vlc
        if not vlc:
            raise HTTPException(400, "VLC is not configured ([players] vlc in config.toml)")
        if vlc.startswith("/") and not Path(vlc).is_file():
            raise HTTPException(400, "VLC was not found at the configured path")
        return launch(launcher.open_at, str(path), row["start_s"] if t is None else t, vlc)

    @app.post("/api/explorer/{video_id}")
    def api_explorer(video_id: int):
        path = video_path(video_id)
        return launch(launcher.show_in_explorer, str(path))

    # ---- web page (last, so it never shadows /api)

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
