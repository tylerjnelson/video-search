"""Playlists: search results as an extended M3U (UTF-8, `.m3u8`) with Windows paths.

One entry per video, best match first. Each entry carries the duration, the file name as the
title and (for VLC; other players ignore it) the start of the matched clip. Videos that are
marked missing, whose file is gone, or whose path cannot be converted to a Windows path are
left out (a Linux path would be useless to a Windows player).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Iterable

from . import db
from .winopen import LaunchError, to_windows_path

_UNSAFE = re.compile(r'[\x00-\x1f\x7f"\\/:*?<>|;,%\']+')
MAX_NAME = 60


def safe_filename(query: str, ext: str = ".m3u8") -> str:
    """A download name from the query: no path separators, quotes, control or shell characters."""
    name = " ".join(_UNSAFE.sub(" ", query).split())[:MAX_NAME].strip(" .")
    return (name or "playlist") + ext


def _one_line(text: str) -> str:
    return " ".join(text.split())


def build_m3u(results: Iterable, con, converter: Callable[[str], str] = to_windows_path) -> str:
    """Extended M3U text for `results` (objects with video_id, start, path, file_name)."""
    lines = ["#EXTM3U"]
    seen: set[int] = set()
    for r in results:
        if r.video_id in seen:
            continue
        seen.add(r.video_id)
        row = con.execute("SELECT path, duration, missing FROM videos WHERE id=?",
                          (r.video_id,)).fetchone()
        if row is None or row["missing"] or not Path(row["path"]).is_file():
            continue
        try:
            win = converter(row["path"])
        except LaunchError:
            continue
        if not win or "\n" in win or "\r" in win:
            continue
        duration = round(row["duration"]) if row["duration"] else -1
        lines.append(f"#EXTINF:{duration},{_one_line(Path(row['path']).name)}")
        lines.append(f"#EXTVLCOPT:start-time={max(0, int(r.start))}")
        lines.append(win)
    return "\n".join(lines) + "\n"


def write_m3u(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
