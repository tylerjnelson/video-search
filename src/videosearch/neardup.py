"""Near-duplicate flagging: re-encoded, resized or lightly edited copies of a video.

Copies with different bytes have different hashes, but their clip vectors are nearly the same.
The video-level score of two videos A and B is built from their clip vectors (all L2-normalised):
for every clip of A the best cosine to any clip of B, averaged over A's clips; the same the
other way round; the score is the smaller of the two. So a short video that is the start of a
longer one scores low from the longer one's side, and a trimmed copy still scores high.

Finding pairs is a two-step search so that it scales to tens of thousands of videos:
1. each video gets a mean vector (normalised); the nearest neighbours by mean vector, above a
   lower pre-threshold, are the candidates (a chunked matrix product, never the whole N x N);
2. only the candidates get the exact clip-level score, and a pair is flagged when the score
   reaches `near_threshold` and the durations are within `near_min_duration_ratio`.

Only the database changes: a video file is never touched. A flagged pair stays flagged until the
user dismisses it; a dismissed pair stays dismissed on every later run. Pairs where either video is
missing, a duplicate record or not indexed are ignored in queries (they come back if the video does).

Incremental by default: a searchable video is "checked" once its vectors were compared against
all others (`near_dup_checked` remembers the embed run it was checked for), so after an ingest
only the new videos are compared (with everything). `all` redoes every video and recomputes the
flagged pairs (dismissed ones are kept).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import Config

log = logging.getLogger(__name__)

PRE_THRESHOLD_MARGIN = 0.10  # mean-vector candidates are taken this far below near_threshold
NEIGHBOURS = 10              # candidates per video in the first pass
CHUNK = 256                  # videos per block of the first pass (CHUNK x N floats at a time)

# Pairs shown to the user or attached to search results: both videos searchable.
VISIBLE = ("a.status='done' AND a.duplicate_of IS NULL AND a.missing=0 "
           "AND b.status='done' AND b.duplicate_of IS NULL AND b.missing=0")
VISIBLE_PAIRS = ("FROM near_duplicates n JOIN videos a ON a.id=n.video_a "
                 f"JOIN videos b ON b.id=n.video_b WHERE n.status='flagged' AND {VISIBLE}")


# --------------------------------------------------------------------------- scoring

def pair_score(a: np.ndarray, b: np.ndarray) -> float:
    """Video-level similarity of two videos given their clip vectors (rows, L2-normalised)."""
    sim = a.astype(np.float32) @ b.astype(np.float32).T
    return float(min(sim.max(axis=1).mean(), sim.max(axis=0).mean()))


def duration_ratio(da: float | None, db_: float | None) -> float | None:
    """Shorter / longer duration, or None when one is unknown."""
    if not da or not db_ or da <= 0 or db_ <= 0:
        return None
    return min(da, db_) / max(da, db_)


def unit_rows(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float32)
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norm == 0, 1, norm)


@dataclass
class Library:
    """Clip vectors of the searchable videos, grouped by video."""
    ids: list[int]                 # video ids, in the order of `means`
    durations: list[float | None]
    clips: np.ndarray              # (all clips, dims) float16, grouped by video
    start: np.ndarray              # first row in `clips` of each video
    count: np.ndarray              # number of clips of each video
    means: np.ndarray              # (videos, dims) float16, normalised mean vectors

    def vectors(self, i: int) -> np.ndarray:
        return self.clips[self.start[i]:self.start[i] + self.count[i]]


def build_library(ids: list[int], durations: list[float | None],
                  vectors: list[np.ndarray]) -> Library:
    """From per-video clip matrices (also used by the tests with synthetic vectors)."""
    if not ids:
        return Library([], [], np.zeros((0, 1), np.float16), np.zeros(0, np.int64),
                       np.zeros(0, np.int64), np.zeros((0, 1), np.float16))
    count = np.array([len(v) for v in vectors], dtype=np.int64)
    start = np.concatenate(([0], np.cumsum(count)[:-1])).astype(np.int64)
    clips = np.concatenate([np.asarray(v) for v in vectors]).astype(np.float16)
    means = unit_rows(np.stack([unit_rows(v).mean(axis=0) for v in vectors])).astype(np.float16)
    return Library(list(ids), list(durations), clips, start, count, means)


def load_library(con: sqlite3.Connection) -> Library:
    """Vectors of all searchable videos that have any (originals, present, not duplicates)."""
    ok = {r["id"]: r for r in con.execute(
        f"SELECT id, duration FROM videos a WHERE a.status='done' AND a.duplicate_of IS NULL "
        "AND a.missing=0")}
    by_video: dict[int, list[tuple[int, np.ndarray]]] = {}
    clip_video = {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT c.id, c.video_id, c.idx FROM clips c")}
    for clip_id, blob in con.execute("SELECT clip_id, embedding FROM clip_vec"):
        vid_idx = clip_video.get(clip_id)
        if vid_idx is not None and vid_idx[0] in ok:
            by_video.setdefault(vid_idx[0], []).append(
                (vid_idx[1], np.frombuffer(blob, dtype=np.float32).astype(np.float16)))
    ids = sorted(by_video)
    vectors = [np.stack([v for _, v in sorted(by_video[i], key=lambda t: t[0])]) for i in ids]
    return build_library(ids, [ok[i]["duration"] for i in ids], vectors)


# --------------------------------------------------------------------------- candidates

def candidate_pairs(lib: Library, queries: list[int], *, pre_threshold: float,
                    neighbours: int = NEIGHBOURS, chunk: int = CHUNK) -> set[tuple[int, int]]:
    """Index pairs (i < j) of videos whose mean vectors are close: for each query video its
    nearest `neighbours` others with cosine of at least `pre_threshold`."""
    out: set[tuple[int, int]] = set()
    n = len(lib.ids)
    if n < 2 or not queries:
        return out
    k = min(neighbours, n - 1)
    means = lib.means.astype(np.float32)          # once: float16 has no fast matrix product
    for s in range(0, len(queries), chunk):
        q = np.asarray(queries[s:s + chunk])
        sims = means[q] @ means.T
        sims[np.arange(len(q)), q] = -2.0                       # not itself
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for row, qi in enumerate(q):
            for j in top[row]:
                if sims[row, j] >= pre_threshold:
                    out.add((int(min(qi, j)), int(max(qi, j))))
    return out


# --------------------------------------------------------------------------- run

@dataclass
class NearDupResult:
    job_id: int | None = None
    videos: int = 0           # searchable videos with vectors
    checked: int = 0          # videos compared with all others in this run
    candidates: int = 0       # pairs that got the exact score
    flagged_new: int = 0      # pairs newly flagged
    flagged: int = 0          # flagged pairs now (visible ones)
    dismissed: int = 0        # pairs the user dismissed
    seconds: float = 0.0
    pairs: list[dict] = field(default_factory=list)   # new pairs: ids, score (for `-v`)
    stopped: str | None = None                         # (a job result like the others; never stops early)
    failures: list[str] = field(default_factory=list)

    _LISTS = ("job_id", "pairs", "stopped", "failures")

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in self._LISTS}

    def report(self) -> dict:
        return {"new_pairs": list(self.pairs)}


def _embed_marks(con: sqlite3.Connection) -> dict[int, str]:
    """video id -> when its embed stage last finished ('' when not recorded)."""
    return {r[0]: r[1] or "" for r in con.execute(
        "SELECT video_id, done_at FROM video_stages WHERE stage='embed'")}


def pending_ids(con: sqlite3.Connection, lib: Library) -> list[int]:
    """Video ids (of `lib`) not checked yet for their current vectors."""
    marks = _embed_marks(con)
    done = {r[0]: r[1] for r in con.execute("SELECT video_id, embed_at FROM near_dup_checked")}
    return [v for v in lib.ids if done.get(v) != marks.get(v, "")]


def update(cfg: Config, con: sqlite3.Connection, *, all_videos: bool = False,
           progress: Callable[[dict], None] | None = None) -> NearDupResult:
    """Find and store flagged pairs (see the module docstring). No job record; see `run`."""
    started = time.monotonic()
    progress = progress or (lambda ev: None)
    result = NearDupResult()
    threshold = cfg.duplicates.near_threshold
    min_ratio = cfg.duplicates.near_min_duration_ratio

    lib = load_library(con)
    result.videos = len(lib.ids)
    pos = {v: i for i, v in enumerate(lib.ids)}
    todo = lib.ids if all_videos else pending_ids(con, lib)
    queries = [pos[v] for v in todo]
    result.checked = len(queries)

    if queries:
        pairs = candidate_pairs(lib, queries, pre_threshold=threshold - PRE_THRESHOLD_MARGIN)
        result.candidates = len(pairs)
        scored: list[tuple[int, int, float]] = []
        for n, (i, j) in enumerate(sorted(pairs)):
            ratio = duration_ratio(lib.durations[i], lib.durations[j])
            if ratio is not None and ratio < min_ratio:
                continue
            score = pair_score(lib.vectors(i), lib.vectors(j))
            if score >= threshold:
                scored.append((lib.ids[i], lib.ids[j], score))
            if n % 200 == 0:
                progress({"stage": "neardup", "done": n, "total": len(pairs), "file": None})
        _store(con, lib, todo, scored, all_videos, result)

    marks = _embed_marks(con)
    con.execute("BEGIN")
    try:
        con.executemany(
            "INSERT INTO near_dup_checked(video_id, embed_at) VALUES (?, ?) "
            "ON CONFLICT(video_id) DO UPDATE SET embed_at=excluded.embed_at",
            [(v, marks.get(v, "")) for v in todo])
    except BaseException:
        con.execute("ROLLBACK")
        raise
    con.execute("COMMIT")
    result.flagged, result.dismissed = counts(con)
    result.seconds = round(time.monotonic() - started, 2)
    return result


def _store(con: sqlite3.Connection, lib: Library, checked: list[int],
           scored: list[tuple[int, int, float]], everything: bool, result: NearDupResult) -> None:
    """Make the flagged pairs of the checked videos the ones just found: scores are updated, flags
    that no longer hold are removed, new pairs added. A dismissed pair is never touched (it
    stays dismissed, with its old score)."""
    found = {(min(a, b), max(a, b)): score for a, b, score in scored}
    con.execute("BEGIN")
    try:
        existing: dict[tuple[int, int], str] = {}
        if everything:
            rows = con.execute("SELECT video_a, video_b, status FROM near_duplicates").fetchall()
        else:
            rows = []
            for i in range(0, len(checked), 400):
                part = checked[i:i + 400]
                q = ",".join("?" * len(part))
                rows += con.execute(
                    "SELECT video_a, video_b, status FROM near_duplicates "
                    f"WHERE video_a IN ({q}) OR video_b IN ({q})", part + part).fetchall()
        for r in rows:
            existing[(r["video_a"], r["video_b"])] = r["status"]
        for key, status in existing.items():
            if status == "flagged" and key not in found:
                con.execute("DELETE FROM near_duplicates WHERE video_a=? AND video_b=?", key)
        for key, score in found.items():
            if existing.get(key) == "dismissed":
                continue
            if key in existing:
                con.execute("UPDATE near_duplicates SET score=? WHERE video_a=? AND video_b=?",
                            (round(score, 4), *key))
                continue
            con.execute("INSERT INTO near_duplicates(video_a, video_b, score) VALUES (?, ?, ?)",
                        (*key, round(score, 4)))
            result.flagged_new += 1
            result.pairs.append({"video_a": key[0], "video_b": key[1], "score": round(score, 4)})
    except BaseException:
        con.execute("ROLLBACK")
        raise
    con.execute("COMMIT")


def counts(con: sqlite3.Connection) -> tuple[int, int]:
    """(flagged pairs where both videos are searchable, dismissed pairs)."""
    flagged = con.execute(f"SELECT COUNT(*) {VISIBLE_PAIRS}").fetchone()[0]
    dismissed = con.execute("SELECT COUNT(*) FROM near_duplicates WHERE status='dismissed'").fetchone()[0]
    return flagged, dismissed


def run(cfg: Config, con: sqlite3.Connection, *, all_videos: bool = False,
        progress: Callable[[dict], None] | None = None) -> NearDupResult:
    """`update` with a job record (CLI and service)."""
    job_id = con.execute("INSERT INTO jobs(kind) VALUES ('neardup')").lastrowid
    status, error = "failed", None
    result = NearDupResult(job_id)
    try:
        result = update(cfg, con, all_videos=all_videos, progress=progress)
        result.job_id = job_id
        status = "done"
    except BaseException as e:
        status, error = ("stopped" if isinstance(e, KeyboardInterrupt) else "failed"), repr(e)
        raise
    finally:
        if con.in_transaction:
            con.execute("ROLLBACK")
        con.execute(
            "UPDATE jobs SET finished_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), status=?, "
            "counts=?, error=? WHERE id=?", (status, json.dumps(result.counts()), error, job_id))
    return result


def update_quietly(cfg: Config, con: sqlite3.Connection) -> NearDupResult | None:
    """The automatic step after an ingest or upgrade: never raises (a failure is logged)."""
    try:
        return update(cfg, con)
    except Exception:
        log.exception("near-duplicate check failed")
        if con.in_transaction:
            con.execute("ROLLBACK")
        return None
