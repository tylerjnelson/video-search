"""Confirmed queries: "this is the video I wanted". A user marks a result card as the right
answer for the query that found it; search then puts that video first for the same or a very
similar query (see `search.py`, retriever "confirmed").

A confirmation belongs to the video (the original's record; a duplicate record reads and writes
its original's). It holds the query text, its normal form `norm` (lower case, whitespace
collapsed), the clip shown on the card (`clip_id`, and `clip_idx` because clip ids change when a
video is re-ingested) and the query's embedding `vec` (float32 bytes of the text embedder's
`embed.DIMS` values, unit length). `vec` is NULL until known: a confirmation restored from the
sidecar has none, and the searcher fills it the next time it runs (it has the embedder).

The sidecar file `confirmed.json` in the video's sidecar folder keeps query text, clip index and
time (not the vector, which can be recomputed), so a rebuilt database gets the confirmations
back when the video is registered again.

Matching: a stored query matches a search when the norms are equal (exact) or the cosine of the
two query vectors is at least `MIN_SIM`. Exact matches rank first, then by cosine.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .fsutil import read_json, write_json

SIDECAR_NAME = "confirmed.json"
MAX_QUERY_CHARS = 300
MAX_PER_VIDEO = 50
# Calibrated with the real query embedder (see spec/architecture.md 7.2): paraphrases and word
# order variants score 0.91-0.99, the same object doing something else 0.62-0.79, unrelated
# queries below 0.4.
MIN_SIM = 0.88


def norm(query: str) -> str:
    """Normal form of a query: lower case, whitespace collapsed."""
    return " ".join(query.lower().split())


def check_query(query) -> str:
    """The trimmed query text; ValueError when empty, not text or too long."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("a query is needed")
    query = " ".join(query.split())
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"a query is at most {MAX_QUERY_CHARS} characters")
    return query


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes | None, dims: int) -> np.ndarray | None:
    if not blob or len(blob) != dims * 4:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- storage

def _original(con: sqlite3.Connection, video_id: int) -> sqlite3.Row | None:
    return con.execute(
        "SELECT o.id, o.sha256 FROM videos v JOIN videos o "
        "ON o.id = COALESCE(v.duplicate_of, v.id) WHERE v.id=?", (video_id,)).fetchone()


def list_confirmed(con: sqlite3.Connection, video_id: int) -> list[dict] | None:
    """The video's confirmed queries (oldest first), or None for an unknown video."""
    row = _original(con, video_id)
    if row is None:
        return None
    return [dict(r) for r in con.execute(
        "SELECT query, clip_id, clip_idx, created_at FROM confirmed_queries "
        "WHERE video_id=? ORDER BY id", (row["id"],))]


def _write_sidecar(con: sqlite3.Connection, sidecars: Path, video_id: int, sha: str) -> None:
    items = [{"query": r["query"], "clip_index": r["clip_idx"], "created_at": r["created_at"]}
             for r in con.execute(
                 "SELECT query, clip_idx, created_at FROM confirmed_queries WHERE video_id=? "
                 "ORDER BY id", (video_id,))]
    path = Path(sidecars) / sha / SIDECAR_NAME
    if items or path.exists():
        write_json(path, {"queries": items})


def confirm(con: sqlite3.Connection, sidecars: Path, video_id: int, query: str,
            clip_id: int | None = None, vec: np.ndarray | None = None) -> list[dict] | None:
    """Save `query` as confirmed for the video (database and sidecar); saving it again only
    refreshes its clip and vector. Returns the video's confirmed queries, or None for an
    unknown video. Raises ValueError for an invalid query or too many confirmations."""
    query = check_query(query)
    row = _original(con, video_id)
    if row is None:
        return None
    key = norm(query)
    idx = None
    if clip_id is not None:
        found = con.execute("SELECT idx FROM clips WHERE id=? AND video_id=?",
                            (clip_id, row["id"])).fetchone()
        if found is None:
            clip_id = None
        else:
            idx = found["idx"]
    blob = None if vec is None else to_blob(vec)
    old = con.execute("SELECT id FROM confirmed_queries WHERE video_id=? AND norm=?",
                      (row["id"], key)).fetchone()
    if old is None:
        n = con.execute("SELECT COUNT(*) FROM confirmed_queries WHERE video_id=?",
                        (row["id"],)).fetchone()[0]
        if n >= MAX_PER_VIDEO:
            raise ValueError(f"at most {MAX_PER_VIDEO} confirmed queries per video")
        con.execute("INSERT INTO confirmed_queries(video_id, clip_id, clip_idx, query, norm, vec, "
                    "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (row["id"], clip_id, idx, query, key, blob, _now()))
    else:
        con.execute("UPDATE confirmed_queries SET clip_id=?, clip_idx=?, vec=COALESCE(?, vec) "
                    "WHERE id=?", (clip_id, idx, blob, old["id"]))
    _write_sidecar(con, sidecars, row["id"], row["sha256"])
    return list_confirmed(con, row["id"])


def unconfirm(con: sqlite3.Connection, sidecars: Path, video_id: int,
              query: str) -> list[dict] | None:
    """Remove a confirmed query (matched by its normal form); returns the remaining ones, or
    None for an unknown video. Removing a query that is not saved changes nothing."""
    row = _original(con, video_id)
    if row is None:
        return None
    con.execute("DELETE FROM confirmed_queries WHERE video_id=? AND norm=?",
                (row["id"], norm(query or "")))
    _write_sidecar(con, sidecars, row["id"], row["sha256"])
    return list_confirmed(con, row["id"])


def read_sidecar(folder: Path) -> list[dict]:
    """Confirmations saved in a sidecar folder (empty when there is no readable file)."""
    try:
        data = read_json(Path(folder) / SIDECAR_NAME)
        out = []
        for item in data.get("queries", []):
            query = check_query(item.get("query"))
            idx = item.get("clip_index")
            out.append({"query": query, "clip_index": idx if isinstance(idx, int) else None,
                        "created_at": str(item.get("created_at") or _now())})
        return out[:MAX_PER_VIDEO]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def restore_from_sidecar(con: sqlite3.Connection, video_id: int, folder: Path) -> int:
    """Give a new video record the confirmations saved in its sidecar folder. Their vectors
    are left empty: the searcher embeds them the next time it runs. Returns how many."""
    items = read_sidecar(folder)
    for it in items:
        con.execute("INSERT OR IGNORE INTO confirmed_queries(video_id, clip_id, clip_idx, query, "
                    "norm, vec, created_at) VALUES (?, NULL, ?, ?, ?, NULL, ?)",
                    (video_id, it["clip_index"], it["query"], norm(it["query"]), it["created_at"]))
    return len(items)


# --------------------------------------------------------------------------- matching

def match(rows: list, qnorm: str, qvec: np.ndarray | None, dims: int,
          min_sim: float = MIN_SIM) -> list[tuple[int, int, float, sqlite3.Row]]:
    """Stored queries matching the search: (0 exact | 1 similar, index in rows, cosine, row),
    best first. `rows` hold `norm` and `vec`; a row without a usable vector can only match
    exactly. `qvec` is None when the query has no vector (exact matches only)."""
    out = []
    for i, r in enumerate(rows):
        v = from_blob(r["vec"], dims)
        sim = float(v @ qvec) if v is not None and qvec is not None else 0.0
        if r["norm"] == qnorm:
            out.append((0, i, sim, r))
        elif sim >= min_sim:
            out.append((1, i, sim, r))
    out.sort(key=lambda t: (t[0], -t[2], t[1]))
    return out
