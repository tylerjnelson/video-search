"""Manual notes: free text a user writes about a video (what happens in it, who is in it, where
it is from) for things no model can see or hear. Search matches them by meaning and by words
(see `search.py`, retriever "notes"). Tags (`tags.py`) are short exact phrases; notes are prose.

Notes belong to the video, not to a clip. They are stored in `videos.notes` on the original's
record and mirrored to `notes.json` in the video's sidecar folder (text only), so a rebuilt
database gets them back when the video is registered again. A duplicate record has no notes of
its own: reading and writing go to its original.

For the meaning match a note is cut into short **pieces** (`split_pieces`), stored in
`note_pieces` with `vec`: the float32 query-embedder vector of the piece (`embed.DIMS` values,
unit length), NULL until the searcher has embedded it (it has the embedder). A video's meaning
score for a query is the best cosine over its pieces.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Callable

import numpy as np

from .confirmed import from_blob, to_blob
from .fsutil import read_json, write_json
from .tags import words

SIDECAR_NAME = "notes.json"
MAX_CHARS = 1000
MAX_PIECES = 20
MIN_PIECE_WORDS = 3          # shorter fragments are merged into a neighbour
MAX_PIECE_WORDS = 30         # longer pieces are cut at word boundaries
WHOLE_NOTE_WORDS = 60        # a note up to this long is also embedded as one piece
# The minimum cosine between a search and one note piece for a meaning hit. Calibrated on the
# query embedder with sample notes: searches paraphrasing a note scored 0.59-0.89 (most above
# 0.68), unrelated searches up to 0.48, and a bare one-word search for a thing the note mentions
# ("cat") up to 0.58, which should not count as a hit. Provisional (spec/deferred.md).
MIN_SIM = 0.62
MIN_WORD_HITS = 2         # query words a note must share for a word hit

_SPLIT = re.compile(r"[;\n]+|(?<=[.!?])\s+")


def normalize_notes(value) -> str:
    """The normal form of a note: lines trimmed, runs of spaces collapsed, blank lines dropped,
    at most `MAX_CHARS` characters. None and blank text give "". ValueError when not text or
    too long."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("notes must be text")
    lines = [" ".join(line.split()) for line in value.replace("\r", "\n").split("\n")]
    text = "\n".join(line for line in lines if line)
    if len(text) > MAX_CHARS:
        raise ValueError(f"notes are at most {MAX_CHARS} characters")
    return text


def split_pieces(text: str) -> list[str]:
    """Pieces of a (normalised) note for embedding: sentences, lines and semicolon parts, with
    fragments under `MIN_PIECE_WORDS` words merged into a neighbour, pieces over
    `MAX_PIECE_WORDS` words cut at word boundaries, plus the whole note (when at most
    `WHOLE_NOTE_WORDS` words and not already a piece). At most `MAX_PIECES`."""
    text = normalize_notes(text)
    if not text:
        return []
    segs = [s.strip() for s in _SPLIT.split(text) if s and s.strip()]
    merged: list[str] = []
    carry = ""                                   # a tiny leading fragment waits for its successor
    for seg in segs:
        if carry:
            seg, carry = f"{carry} {seg}", ""
        if len(seg.split()) < MIN_PIECE_WORDS:
            if merged:
                merged[-1] = f"{merged[-1]} {seg}"
            else:
                carry = seg
            continue
        merged.append(seg)
    if carry:                                    # the whole note is one tiny fragment
        merged.append(carry)
    pieces: list[str] = []
    for seg in merged:
        ws = seg.split()
        if len(ws) <= MAX_PIECE_WORDS:
            pieces.append(seg)
            continue
        n = -(-len(ws) // MAX_PIECE_WORDS)       # equal-sized chunks
        size = -(-len(ws) // n)
        pieces.extend(" ".join(ws[i:i + size]) for i in range(0, len(ws), size))
    whole = " ".join(text.split())
    keep_whole = len(whole.split()) <= WHOLE_NOTE_WORDS and whole not in pieces
    pieces = pieces[:MAX_PIECES - 1 if keep_whole else MAX_PIECES]
    if keep_whole:
        pieces.append(whole)
    return pieces


def match_words(text: str, query_words: list[str],
                ignore: frozenset[str] = frozenset()) -> tuple[bool, bool]:
    """(full, partial) word match of a note with a query given as its word list. Stop words in
    `ignore` do not count. Full: every remaining query word is a whole word of the note, and
    there are at least `MIN_WORD_HITS` of them. Partial: at least `MIN_WORD_HITS` and at least
    half of them are; a full match is also partial. A single shared word ("cat") is no word hit:
    with it, a one-word search would put every note mentioning the word first. Such searches
    still count through meaning (`MIN_SIM`)."""
    content = [w for w in query_words if w not in ignore]
    have = set(words(text))
    n = sum(1 for w in content if w in have)
    if n < MIN_WORD_HITS:
        return False, False
    return n == len(content), 2 * n >= len(content)


# --------------------------------------------------------------------------- storage

def _original(con: sqlite3.Connection, video_id: int) -> sqlite3.Row | None:
    return con.execute(
        "SELECT o.id, o.sha256, o.notes FROM videos v JOIN videos o "
        "ON o.id = COALESCE(v.duplicate_of, v.id) WHERE v.id=?", (video_id,)).fetchone()


def get_notes(con: sqlite3.Connection, video_id: int) -> str | None:
    """The video's notes ("" for none), or None for an unknown video (a duplicate shows its
    original's)."""
    row = _original(con, video_id)
    return None if row is None else (row["notes"] or "")


def _store(con: sqlite3.Connection, original_id: int, text: str) -> None:
    """Write the note and its pieces; pieces whose text is unchanged keep their vector."""
    old = {r["text"]: r["vec"] for r in con.execute(
        "SELECT text, vec FROM note_pieces WHERE video_id=?", (original_id,))}
    con.execute("UPDATE videos SET notes=? WHERE id=?", (text or None, original_id))
    con.execute("DELETE FROM note_pieces WHERE video_id=?", (original_id,))
    for i, piece in enumerate(split_pieces(text)):
        con.execute("INSERT INTO note_pieces(video_id, idx, text, vec) VALUES (?, ?, ?, ?)",
                    (original_id, i, piece, old.get(piece)))


def set_notes(con: sqlite3.Connection, sidecars: Path, video_id: int, value) -> str | None:
    """Replace the video's notes (database and sidecar file); returns the normalised text
    ("" for none), or None for an unknown video. Raises ValueError for invalid notes."""
    text = normalize_notes(value)
    row = _original(con, video_id)
    if row is None:
        return None
    _store(con, row["id"], text)
    path = Path(sidecars) / row["sha256"] / SIDECAR_NAME
    if text or path.exists():
        write_json(path, {"notes": text})
    return text


def read_sidecar(folder: Path) -> str:
    """Notes saved in a sidecar folder ("" when there is no readable file)."""
    try:
        return normalize_notes(read_json(Path(folder) / SIDECAR_NAME).get("notes"))
    except (OSError, ValueError, AttributeError):
        return ""


def restore_from_sidecar(con: sqlite3.Connection, video_id: int, folder: Path) -> str:
    """Give a video record without notes the ones saved in its sidecar folder. The piece
    vectors are left empty: the searcher embeds them the next time it runs."""
    text = read_sidecar(folder)
    if text and con.execute("SELECT 1 FROM videos WHERE id=? AND notes IS NULL",
                            (video_id,)).fetchone():
        _store(con, video_id, text)
    return text


# --------------------------------------------------------------------------- meaning match

def ensure_vectors(con: sqlite3.Connection, rows: list[dict],
                   embed_fn: Callable[[str], np.ndarray], dims: int) -> None:
    """Embed the pieces in `rows` (dicts with id, text, vec) that have no usable vector, with
    `embed_fn` (the query-side embedding), and save them. Updates the dicts."""
    for r in rows:
        if from_blob(r["vec"], dims) is None:
            r["vec"] = to_blob(embed_fn(r["text"]))
            con.execute("UPDATE note_pieces SET vec=? WHERE id=?", (r["vec"], r["id"]))


def best_similarity(rows: list[dict], qvec: np.ndarray, dims: int) -> float | None:
    """The best cosine of the query vector with the vectors of `rows` (None without any)."""
    best = None
    for r in rows:
        v = from_blob(r["vec"], dims)
        if v is not None:
            s = float(v @ qvec)
            best = s if best is None or s > best else best
    return best


def piece_similarities(con: sqlite3.Connection, video_id: int, qvec: np.ndarray,
                       embed_fn: Callable[[str], np.ndarray], dims: int) -> list[tuple[str, float]]:
    """(piece text, cosine with the query vector) for each piece of the video's notes, in
    order. Missing piece vectors are embedded and saved. For calibrating `MIN_SIM`."""
    row = _original(con, video_id)
    if row is None:
        return []
    rows = [dict(r) for r in con.execute(
        "SELECT id, text, vec FROM note_pieces WHERE video_id=? ORDER BY idx", (row["id"],))]
    ensure_vectors(con, rows, embed_fn, dims)
    return [(r["text"], float(from_blob(r["vec"], dims) @ qvec)) for r in rows]
