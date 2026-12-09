"""Finding inbox files that are ready to ingest."""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

VIDEO_EXTS = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".wmv", ".gif"})


def is_video_name(name: str) -> bool:
    if name.startswith((".", "~$")):
        return False
    return Path(name).suffix.lower() in VIDEO_EXTS


def video_files(folder: Path) -> list[Path]:
    """Video files directly inside `folder` (subfolders such as _failed are ignored)."""
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and is_video_name(p.name))


@dataclass
class InboxScan:
    ready: list[Path]
    waiting: list[Path]  # modified too recently: probably still being copied or downloaded


def scan_inbox(inbox: Path, stable_seconds: float, now: float | None = None) -> InboxScan:
    """Split inbox videos into ready and still-changing.

    A Windows copy keeps the modified time at "now" while writing and sets the
    source's original time when it finishes, so an old modified time means the
    copy is complete. (Size is useless here: the full size is allocated up front.)
    """
    now = time.time() if now is None else now
    ready, waiting = [], []
    for p in video_files(inbox):
        try:
            mtime = p.stat().st_mtime
        except FileNotFoundError:
            continue
        (ready if now - mtime >= stable_seconds else waiting).append(p)
    return InboxScan(ready, waiting)


# Arrival checks run by an ingest on the files the scan found ready (see `arrived`).
SETTLE_SECONDS = 2.0        # size and modified time must hold still this long
ARRIVING_GRACE_S = 600      # a file that won't decode waits this long after its last change


def _signature(p: Path) -> tuple[int, int] | None:
    try:
        st = p.stat()
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def incomplete(path: Path) -> str | None:
    """Why `path` does not look fully written yet, or None when it reads as a whole video:
    ffprobe must read it (an MP4 whose index is not written yet fails here) and the last
    seconds of the picture must decode (a copy or download that has not filled the end fails
    here)."""
    from .probe import ProbeError, decodable_end, probe

    try:
        info, raw = probe(path)
        start = float((raw.get("format") or {}).get("start_time") or 0.0)
        end = decodable_end(path, info.duration, start, timeout=120)
    except ProbeError as e:
        return f"not readable as a video yet ({e})"
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return f"not readable yet ({e})"
    if end is not None:
        return f"the picture stops at {end:.1f}s of {info.duration:.1f}s"
    return None


def arrived(paths: list[Path], stable_seconds: float, now: float | None = None,
            sleep: Callable[[float], None] = time.sleep,
            check: Callable[[Path], str | None] = incomplete) -> tuple[list[Path], list[Path]]:
    """Split files the scan found ready into (arrived, still arriving).

    The modified-time rule in `scan_inbox` misses a writer that pauses, and a file that
    keeps an old modified time while it is filled in. So, before an ingest:
    1. size and modified time must not change over `SETTLE_SECONDS` (one wait for the batch);
    2. the file must read and decode to its end (`incomplete`). One that does not, and changed
       less than `ARRIVING_GRACE_S` ago, waits for a later run; an older one goes ahead, and
       the ingest handles it as a damaged file (its decodable part is kept) or fails it.
    `stable_seconds = 0` turns these checks off, as it turns off the wait."""
    if stable_seconds <= 0 or not paths:
        return list(paths), []
    before = {p: _signature(p) for p in paths}
    sleep(min(SETTLE_SECONDS, stable_seconds))
    now = time.time() if now is None else now
    ready, waiting = [], []
    for p in paths:
        sig = _signature(p)
        if sig is None:
            continue                                  # gone (moved away)
        if sig != before[p]:
            log.info("wait %s: still changing", p.name)
            waiting.append(p)
            continue
        why = check(p)
        if why and now - sig[1] / 1e9 < ARRIVING_GRACE_S:
            log.info("wait %s: looks incomplete (%s)", p.name, why)
            waiting.append(p)
            continue
        ready.append(p)
    return ready, waiting


def failed_count(con) -> int:
    """`failed` records whose file is still in `_failed`. A record whose file was put back for a
    retry, or deleted, is left in the database (a retry finds it by content) but not counted, as
    in the Manage tab's list of failed files."""
    return sum(1 for (path,) in con.execute("SELECT path FROM videos WHERE status='failed'")
               if Path(path).is_file())
