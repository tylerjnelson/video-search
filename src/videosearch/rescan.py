"""Rescan the library folder: follow files that were moved or renamed, flag lost ones.

Only the database changes; no video file is ever moved, renamed or deleted here. Each indexed
video (original or duplicate record) is looked up by its stored path first. A file whose size and
modified time still match is trusted without reading it. Anything else is matched by sha256: first
among unclaimed library files of the same size (and modified time), then among the other files of
that size. Size is a necessary condition, so files of other sizes are never read.

- a record whose file is found elsewhere gets the new path (and file name); an original whose
  file is gone but one of whose duplicate records still has its file is pointed at that copy, and
  the copy's record is removed (database row only);
- a record whose file is nowhere is marked `missing` (hidden from search, index kept), and comes
  back as soon as the file is found again;
- a file found in another group folder (the first folder under the library) was moved by the user:
  it is locked against automatic regrouping; found in the unsorted folder or the library folder
  itself, it is unlocked (see `groups`);
- a library file nothing points to is recorded as a duplicate if it is a copy of an indexed video
  whose own file exists, else reported as unindexed (move it to the inbox to ingest it).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import FAILED_DIRNAME, Config
from .fsutil import sha256_file
from .groups import group_of
from .inbox import is_video_name

log = logging.getLogger(__name__)

MTIME_TOLERANCE = 1.0   # seconds; some file systems keep a coarser modified time


@dataclass
class RescanResult:
    job_id: int
    checked: int = 0          # indexed videos looked at
    unchanged: int = 0
    rematched: int = 0        # found at a new path (moved or renamed)
    missing: int = 0          # no file found (includes those already missing before)
    restored: int = 0         # were missing, file found again
    new_duplicates: int = 0   # library files that copy an indexed video, now recorded
    unindexed: int = 0
    hashed: int = 0           # files read to compute a sha256
    skipped_recent: int = 0   # modified too recently (probably still being copied)
    seconds: float = 0.0
    stopped: str | None = None
    failures: list[str] = field(default_factory=list)
    moved: list[tuple[str, str]] = field(default_factory=list)       # (old path, new path)
    missing_paths: list[str] = field(default_factory=list)
    duplicate_paths: list[str] = field(default_factory=list)
    unindexed_paths: list[str] = field(default_factory=list)

    _LISTS = ("job_id", "failures", "moved", "missing_paths", "duplicate_paths",
              "unindexed_paths", "stopped")

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in self._LISTS}

    def report(self) -> dict:
        """The path lists (for the job record in the service and for `-v`)."""
        return {"moved": [{"from": a, "to": b} for a, b in self.moved],
                "missing": list(self.missing_paths),
                "new_duplicates": list(self.duplicate_paths),
                "unindexed": list(self.unindexed_paths)}


def walk_library(library: Path) -> dict[str, tuple[int, float]]:
    """Video files under `library` (recursively): path -> (size, mtime).

    Skips the `_failed` folder, hidden folders and the files the inbox scan skips."""
    found: dict[str, tuple[int, float]] = {}
    for root, dirs, files in os.walk(library):
        dirs[:] = sorted(d for d in dirs if d != FAILED_DIRNAME and not d.startswith("."))
        for name in sorted(files):
            if not is_video_name(name):
                continue
            path = os.path.join(root, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            found[path] = (st.st_size, st.st_mtime)
    return found


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rescan(cfg: Config, con: sqlite3.Connection, *, now: float | None = None,
           progress: Callable[[dict], None] | None = None) -> RescanResult:
    job_id = con.execute("INSERT INTO jobs(kind) VALUES ('rescan')").lastrowid
    result = RescanResult(job_id)
    started = time.monotonic()
    status, error = "failed", None
    try:
        _rescan(cfg, con, result, time.time() if now is None else now, progress or (lambda ev: None))
        status = "done"
    except BaseException as e:
        status, error = ("stopped" if isinstance(e, KeyboardInterrupt) else "failed"), repr(e)
        raise
    finally:
        if con.in_transaction:
            con.execute("ROLLBACK")
        result.seconds = round(time.monotonic() - started, 2)
        con.execute(
            "UPDATE jobs SET finished_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), status=?, "
            "counts=?, error=? WHERE id=?",
            (status, json.dumps(result.counts()), error, job_id))
    return result


def missing_placeholder(path: str, vid: int) -> str:
    """The stored path of a missing video whose last name another file now has."""
    return f"{path} [missing {vid}]"


def _rescan(cfg: Config, con: sqlite3.Connection, result: RescanResult, now: float,
            progress: Callable[[dict], None]) -> None:
    stable = cfg.ingest.stable_seconds
    hashes: dict[str, str] = {}

    def sha(path: str) -> str:
        if path not in hashes:
            hashes[path] = sha256_file(Path(path))
            result.hashed += 1
        return hashes[path]

    progress({"stage": "scan", "done": 0, "total": 0, "file": None})
    found = walk_library(cfg.folders.library)
    rows = con.execute(
        "SELECT id, sha256, path, size, mtime, status, duplicate_of, missing, group_locked FROM videos "
        "WHERE status IN ('done', 'duplicate') ORDER BY id").fetchall()
    result.checked = len(rows)

    def recent(mtime: float) -> bool:
        return now - mtime < stable

    refresh: list[tuple[int, int, float]] = []    # (id, size, mtime) of files that match by hash
    present: dict[int, str] = {}                  # id -> path, records whose file is where stored
    pending = []                                  # records to look for elsewhere
    clear_missing: list[int] = []

    # 1. the stored path
    for i, r in enumerate(rows):
        progress({"stage": "check", "done": i, "total": len(rows), "file": Path(r["path"]).name})
        try:
            st = os.stat(r["path"])
            ok = os.path.isfile(r["path"])
        except OSError:
            ok = False
        if not ok:
            pending.append(r)
            continue
        same = r["size"] == st.st_size and abs(r["mtime"] - st.st_mtime) <= MTIME_TOLERANCE
        if not same and recent(st.st_mtime):
            result.skipped_recent += 1            # being written: leave the record alone
        elif not same:
            if sha(r["path"]) != r["sha256"]:
                pending.append(r)                 # other content under this name (renamed over)
                continue
            refresh.append((r["id"], st.st_size, st.st_mtime))
        present[r["id"]] = r["path"]
        if r["missing"]:
            clear_missing.append(r["id"])
            result.restored += 1
        else:
            result.unchanged += 1

    # 2. look for the others among library files nothing points to
    claimed = set(present.values())
    free = {p: v for p, v in found.items() if p not in claimed and not recent(v[1])}
    result.skipped_recent += sum(1 for p, v in found.items() if p not in claimed and recent(v[1]))
    by_size: dict[int, list[str]] = {}
    for p, (size, _) in free.items():
        by_size.setdefault(size, []).append(p)

    updates: list[tuple[int, str, int, float]] = []     # (id, new path, size, mtime)
    locks: list[tuple[int, int]] = []                   # (id, group_locked) after a move by the user
    flag_missing: list[int] = []
    promoted: set[int] = set()                          # duplicate records that became the original
    for i, r in enumerate(pending):
        progress({"stage": "match", "done": i, "total": len(pending), "file": Path(r["path"]).name})
        cands = [p for p in by_size.get(r["size"], []) if p in free]
        quick = [p for p in cands if abs(free[p][1] - r["mtime"]) <= MTIME_TOLERANCE]
        match = next((p for p in quick + [p for p in cands if p not in quick]
                      if sha(p) == r["sha256"]), None)
        if match is None and r["duplicate_of"] is None and r["status"] == "done":
            # The original's file is gone but a copy of it is still there: the copy takes over
            # (same content, so the index fits it); its own record goes.
            copy = next((d for d in rows if d["duplicate_of"] == r["id"] and d["id"] in present
                         and d["id"] not in promoted), None)
            if copy is not None:
                promoted.add(copy["id"])
                present.pop(copy["id"])
                if copy["id"] in clear_missing:
                    clear_missing.remove(copy["id"])
                    result.restored -= 1
                else:
                    result.unchanged -= 1
                st = os.stat(copy["path"])
                updates.append((r["id"], copy["path"], st.st_size, st.st_mtime))
                present[r["id"]] = copy["path"]
                if r["missing"]:
                    clear_missing.append(r["id"])
                    result.restored += 1
                else:
                    result.rematched += 1
                result.moved.append((r["path"], copy["path"]))
                continue
        if match is None:
            result.missing += 1
            result.missing_paths.append(r["path"])
            if not r["missing"]:
                flag_missing.append(r["id"])
            continue
        size, mtime = free.pop(match)
        updates.append((r["id"], match, size, mtime))
        present[r["id"]] = match
        if r["missing"]:
            clear_missing.append(r["id"])
            result.restored += 1
        else:
            result.rematched += 1
        if match != r["path"]:
            result.moved.append((r["path"], match))
            # The program's own moves change the stored path itself, so a file found elsewhere was
            # moved by the user: into a group folder it stays there (locked); back to the
            # unsorted folder or the library folder it is free to be regrouped again.
            old_group, new_group = group_of(cfg, r["path"]), group_of(cfg, match)
            if new_group == "" and r["group_locked"]:
                locks.append((r["id"], 0))
            elif new_group and new_group != old_group:
                locks.append((r["id"], 1))
        log.debug("found %s at %s", r["path"], match)

    # 3. library files no record points to: copies of an indexed video, or unindexed
    originals = {r["sha256"]: r["id"] for r in rows
                 if r["duplicate_of"] is None and r["status"] == "done" and r["id"] in present}
    sizes = {r["size"] for r in rows if r["id"] in originals.values()}
    # Paths whose file is accounted for. The stored path of a record whose file is gone is not
    # taken: another file may now have that name (a file deleted and another renamed to it).
    taken = set(present.values())
    new_dups: list[tuple[str, str, int, float, int]] = []   # (sha, path, size, mtime, original id)
    for p in sorted(free):
        size, mtime = free[p]
        digest = sha(p) if size in sizes else None
        if digest in originals and p not in taken:
            new_dups.append((digest, p, size, mtime, originals[digest]))
            result.new_duplicates += 1
            result.duplicate_paths.append(p)
        else:
            result.unindexed += 1
            result.unindexed_paths.append(p)

    # A record whose file is gone keeps its last path for display, unless that name now belongs
    # to another file: then it gets a placeholder (paths are unique). A later rescan that finds
    # its content again sets the real path.
    gone = {r["path"]: r["id"] for r in rows if r["id"] not in present and r["id"] not in promoted}
    needed = {u[1] for u in updates} | {d[1] for d in new_dups}
    displaced = [(gone[p], missing_placeholder(p, gone[p])) for p in sorted(needed) if p in gone]

    # write everything in one transaction; paths are unique, so records that swap names first
    # get a placeholder
    con.execute("BEGIN")
    try:
        for vid in promoted:
            con.execute("DELETE FROM videos WHERE id=?", (vid,))
        for vid, placeholder in displaced:
            con.execute("UPDATE videos SET path=? WHERE id=?", (placeholder, vid))
        for vid, size, mtime in refresh:
            con.execute("UPDATE videos SET size=?, mtime=? WHERE id=?", (size, mtime, vid))
        for vid, *_ in updates:
            con.execute("UPDATE videos SET path=? WHERE id=?", (f"moving:{vid}", vid))
        for vid, path, size, mtime in updates:
            con.execute("UPDATE videos SET path=?, orig_name=?, size=?, mtime=? WHERE id=?",
                        (path, Path(path).name, size, mtime, vid))
        for vid, value in locks:
            con.execute("UPDATE videos SET group_locked=? WHERE id=?", (value, vid))
        for vid in clear_missing:
            con.execute("UPDATE videos SET missing=0 WHERE id=?", (vid,))
        for vid in flag_missing:
            con.execute("UPDATE videos SET missing=1 WHERE id=?", (vid,))
        for digest, path, size, mtime, original_id in new_dups:
            con.execute(
                "INSERT INTO videos(sha256, path, orig_name, size, mtime, status, duplicate_of, "
                "ingested_at) VALUES (?, ?, ?, ?, ?, 'duplicate', ?, ?)",
                (digest, path, Path(path).name, size, mtime, original_id, _utc_now()))
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    progress({"stage": "done", "done": 1, "total": 1, "file": None})
