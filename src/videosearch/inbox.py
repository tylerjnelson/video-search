"""Finding inbox files that are ready to ingest."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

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


def failed_count(con) -> int:
    """`failed` records whose file is still in `_failed`. A record whose file was put back for a
    retry, or deleted, is left in the database (a retry finds it by content) but not counted, as
    in the Manage tab's list of failed files."""
    return sum(1 for (path,) in con.execute("SELECT path FROM videos WHERE status='failed'")
               if Path(path).is_file())
