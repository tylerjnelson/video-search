"""Manual tags: short phrases a user types onto a video (a song title, a nickname, an inside
joke) for things no model can see or hear. Search matches them (see `search.py`, retriever "tag").

Tags belong to the video, not to a clip. They are stored in `videos.tags` (the normalised
phrases joined by ", ") on the original's record and mirrored to `tags.json` in the video's
sidecar folder, so a rebuilt database gets them back when the video is registered again. A
duplicate record has no tags of its own: reading and writing go to its original.

Normal form of a tag: trimmed, lower case, inner whitespace collapsed, no commas (a comma
separates tags), no empty or repeated tags, input order kept.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .fsutil import read_json, write_json

SIDECAR_NAME = "tags.json"
MAX_TAGS = 50
MAX_TAG_CHARS = 80
_WORD = re.compile(r"\w+(?:['-]\w+)*")


def normalize_tags(value) -> list[str]:
    """The normalised tag list for a list of strings, a comma-separated string or None.

    Raises ValueError when there are too many tags or one is too long."""
    if value is None:
        return []
    items = [value] if isinstance(value, str) else list(value)
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError("tags must be text")
        for part in item.split(","):
            tag = " ".join(part.lower().split())
            if not tag:
                continue
            if len(tag) > MAX_TAG_CHARS:
                raise ValueError(f"a tag is at most {MAX_TAG_CHARS} characters")
            if tag not in out:
                out.append(tag)
    if len(out) > MAX_TAGS:
        raise ValueError(f"at most {MAX_TAGS} tags per video")
    return out


def join_tags(tags: list[str]) -> str | None:
    return ", ".join(tags) or None


def split_tags(stored: str | None) -> list[str]:
    return [t for t in (stored or "").split(", ") if t]


def words(text: str) -> list[str]:
    """Lower-case word tokens of a tag or a query (inner ' and - stay in the word)."""
    return _WORD.findall(text.lower())


def match_tags(tags: list[str], query_words: list[str],
               ignore: frozenset[str] = frozenset()) -> tuple[bool, set[int]]:
    """How a video's tags match a query, given as its word list.

    Returns (full, covered): `full` is True when some tag's words occur as a whole-word
    sequence in the query (so a one-word tag equals a query word, and "zorblat quux" is found in
    "cat singing zorblat quux"); `covered` holds the query word positions matched, by full
    matches and by partial ones (a query word equal to one word of a multi-word tag; words in
    `ignore`, such as stop words, never count for partial matches)."""
    full = False
    covered: set[int] = set()
    for tag in tags:
        tw = words(tag)
        if not tw:
            continue
        n = len(tw)
        hit = False
        for i in range(len(query_words) - n + 1):
            if query_words[i:i + n] == tw:
                hit = True
                covered.update(range(i, i + n))
        if hit:
            full = True
        elif n > 1:
            for i, w in enumerate(query_words):
                if w in tw and w not in ignore:
                    covered.add(i)
    return full, covered


# --------------------------------------------------------------------------- storage

def _original(con: sqlite3.Connection, video_id: int) -> sqlite3.Row | None:
    return con.execute(
        "SELECT o.id, o.sha256, o.tags FROM videos v JOIN videos o "
        "ON o.id = COALESCE(v.duplicate_of, v.id) WHERE v.id=?", (video_id,)).fetchone()


def get_tags(con: sqlite3.Connection, video_id: int) -> list[str] | None:
    """The video's tags, or None for an unknown video (a duplicate shows its original's)."""
    row = _original(con, video_id)
    return None if row is None else split_tags(row["tags"])


def set_tags(con: sqlite3.Connection, sidecars: Path, video_id: int, value) -> list[str] | None:
    """Replace the video's tags (database and sidecar file); returns the normalised list, or
    None for an unknown video. Raises ValueError for invalid tags."""
    tags = normalize_tags(value)
    row = _original(con, video_id)
    if row is None:
        return None
    con.execute("UPDATE videos SET tags=? WHERE id=?", (join_tags(tags), row["id"]))
    folder = Path(sidecars) / row["sha256"]
    if tags:
        write_json(folder / SIDECAR_NAME, {"tags": tags})
    elif (folder / SIDECAR_NAME).exists():
        write_json(folder / SIDECAR_NAME, {"tags": []})
    return tags


def read_sidecar(folder: Path) -> list[str]:
    """Tags saved in a sidecar folder (empty when there is no readable file)."""
    try:
        data = read_json(Path(folder) / SIDECAR_NAME)
        return normalize_tags(data.get("tags"))
    except (OSError, ValueError, AttributeError):
        return []


def restore_from_sidecar(con: sqlite3.Connection, video_id: int, folder: Path) -> list[str]:
    """Give a video record without tags the ones saved in its sidecar folder."""
    tags = read_sidecar(folder)
    if tags:
        con.execute("UPDATE videos SET tags=? WHERE id=? AND tags IS NULL",
                    (join_tags(tags), video_id))
    return tags
