"""Forget lost videos: remove their index entries and sidecar data, never a video file.

A video is "lost" when a rescan flagged it `missing`. Forgetting removes, in one database
transaction, the `videos` row, its clips (the triggers clean the keyword indexes and the clip
vector), the stage markers and any near-duplicate rows that mention it. After the commit the
sidecar folder `<sidecars>/<sha256>/` is deleted, but only when no other video record (any status)
shares that sha256. Only that one folder, directly inside the sidecars folder, is ever deleted
(checked on resolved paths); video files are never touched.
"""

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config

log = logging.getLogger(__name__)


class ForgetError(Exception):
    """The request cannot be done; `status` is the HTTP status the service answers with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class ForgetResult:
    forgotten: list[int] = field(default_factory=list)   # video ids removed from the index
    skipped: list[int] = field(default_factory=list)     # originals with a copy still present
    sidecars_removed: int = 0


def missing_videos(con: sqlite3.Connection) -> list[sqlite3.Row]:
    return con.execute("SELECT * FROM videos WHERE missing=1 ORDER BY id").fetchall()


def _copies(con: sqlite3.Connection, video_id: int) -> list[sqlite3.Row]:
    return con.execute("SELECT id, missing FROM videos WHERE duplicate_of=? ORDER BY id",
                       (video_id,)).fetchall()


def _expand(con: sqlite3.Connection, video_ids: list[int]) -> list[int]:
    """The ids to remove for the requested ones (adding the missing copies of an original).

    Raises `ForgetError` for an unknown or present video, or an original with a present copy."""
    out: list[int] = []
    for vid in video_ids:
        row = con.execute("SELECT id, missing FROM videos WHERE id=?", (vid,)).fetchone()
        if row is None:
            raise ForgetError(404, "unknown video")
        if not row["missing"]:
            raise ForgetError(409, "only videos whose file is missing can be forgotten")
        for copy in _copies(con, vid):
            if not copy["missing"]:
                raise ForgetError(409, "a copy of this video is still in the library; "
                                       "run Rescan first")
            if copy["id"] not in out:
                out.append(copy["id"])
        if vid not in out:
            out.append(vid)
    return out


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _remove_sidecars(cfg: Config, sha: str) -> bool:
    """Delete `<sidecars>/<sha>/` (a direct child of the sidecars folder only)."""
    root = cfg.folders.sidecars.resolve()
    target = root / sha
    try:
        if not _SHA256.fullmatch(sha or "") or target.is_symlink() or not target.is_dir():
            return False
        if target.resolve().parent != root:
            log.error("refusing to delete %s: not directly inside %s", target, root)
            return False
        shutil.rmtree(target.resolve())
        return True
    except OSError:
        log.exception("could not delete the sidecar folder %s", target)
        return False


def _forget(cfg: Config, con: sqlite3.Connection, requested: list[int],
            result: ForgetResult) -> None:
    con.execute("BEGIN IMMEDIATE")
    try:
        ids = _expand(con, requested)
        shas = {r[0] for r in con.execute(
            f"SELECT sha256 FROM videos WHERE id IN ({','.join('?' * len(ids))})", ids)}
        for table, column in (("near_duplicates", "video_a"), ("near_duplicates", "video_b"),
                              ("near_dup_checked", "video_id"), ("video_stages", "video_id"),
                              ("clips", "video_id")):
            con.execute(f"DELETE FROM {table} WHERE {column} IN ({','.join('?' * len(ids))})", ids)
        # copies reference their original, so they go first
        for r in con.execute(f"SELECT id FROM videos WHERE id IN ({','.join('?' * len(ids))}) "
                             "ORDER BY duplicate_of IS NULL, id", ids).fetchall():
            con.execute("DELETE FROM videos WHERE id=?", (r["id"],))
        still_used = {sha for sha in shas
                      if con.execute("SELECT 1 FROM videos WHERE sha256=? LIMIT 1",
                                     (sha,)).fetchone()}
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    result.forgotten.extend(i for i in ids if i not in result.forgotten)
    for sha in sorted(shas - still_used):
        if _remove_sidecars(cfg, sha):
            result.sidecars_removed += 1


def forget(cfg: Config, con: sqlite3.Connection, video_id: int) -> ForgetResult:
    """Forget one missing video (and its missing copies); `ForgetError` if that is not allowed."""
    result = ForgetResult()
    _forget(cfg, con, [video_id], result)
    return result


def forget_all(cfg: Config, con: sqlite3.Connection) -> ForgetResult:
    """Forget every missing video except originals that still have a present copy."""
    result = ForgetResult()
    for row in missing_videos(con):
        if con.execute("SELECT 1 FROM videos WHERE id=? AND missing=1", (row["id"],)).fetchone() is None:
            continue                                  # went with its original already
        try:
            _forget(cfg, con, [row["id"]], result)
        except ForgetError as e:
            if e.status != 409:
                raise
            result.skipped.append(row["id"])
    return result
