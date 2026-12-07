"""File helpers: hashing, collision-safe moves, atomic JSON writes."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def unique_destination(folder: Path, name: str) -> Path:
    """`folder/name`, or `folder/stem (2).ext`, `(3)`... if that is taken."""
    dest = folder / name
    if not dest.exists():
        return dest
    stem, suffix = Path(name).stem, Path(name).suffix
    n = 2
    while (dest := folder / f"{stem} ({n}){suffix}").exists():
        n += 1
    return dest


def move_unique(src: Path, folder: Path) -> Path:
    """Move `src` into `folder` without overwriting anything; returns the new path."""
    folder.mkdir(parents=True, exist_ok=True)
    dest = unique_destination(folder, src.name)
    try:
        os.rename(src, dest)  # same filesystem: atomic
    except OSError:
        shutil.move(src, dest)
    return dest


def write_json(path: Path, data) -> None:
    """Write JSON via a temp file + rename so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
