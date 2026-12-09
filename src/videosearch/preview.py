"""Browser preview copies for videos whose picture size changes mid-stream.

Some web videos change their picture size from frame to frame, often on purpose: a frame
that shrinks to 1x1 or bounces in height. A browser plays such a stream with a decoder reset
at every change, and some browsers then flash the whole window. For those videos the ingest
writes `preview.mp4` next to the other sidecars: every frame fitted (aspect kept) and
letterboxed into one fixed size, so the effect still shows but the stream never changes size.
The page plays that copy; Open, Open at and Explorer still use the original file.

Only keyframes are read to find size changes (VP8 and H.264 can change size only at a
keyframe), which takes milliseconds even for long files.
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

PREVIEW_NAME = "preview.mp4"
PREVIEW_MAX_SIDE = 1280
TIMEOUT = 1800


def keyframe_sizes(path: Path) -> set[tuple[int, int]]:
    """Distinct (width, height) of the first video stream's keyframes, as stored (before
    any rotation)."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-skip_frame", "nokey", "-select_streams", "v:0",
         "-show_entries", "frame=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=600, process_group=0,
    )
    sizes = set()
    for line in r.stdout.splitlines():
        parts = line.strip().split(",")
        try:
            w, h = int(parts[0]), int(parts[1])
        except (IndexError, ValueError):
            continue
        if w > 0 and h > 0:
            sizes.add((w, h))
    return sizes


def preview_size(sizes: set[tuple[int, int]], rotated: bool = False,
                 max_side: int = PREVIEW_MAX_SIDE) -> tuple[int, int]:
    """The box every frame is fitted into: the widest width by the tallest height, long side
    at most `max_side`, even sides."""
    w = max(s[0] for s in sizes)
    h = max(s[1] for s in sizes)
    if rotated:
        w, h = h, w
    scale = min(1.0, max_side / max(w, h))
    return max(2, round(w * scale / 2) * 2), max(2, round(h * scale / 2) * 2)


def make_preview(path: Path, dest: Path, size: tuple[int, int]) -> None:
    """Write an H.264/AAC MP4 of `path` with every frame fitted into `size` (letterboxed).

    The filters are rebuilt at each size change (ffmpeg's default), and the pad keeps the
    output size fixed, so the encoder always gets the same size."""
    w, h = size
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1")
    tmp = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-max_error_rate", "1", "-i", str(path),
           "-map", "0:v:0", "-map", "0:a:0?", "-vf", vf,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-f", "mp4", str(tmp)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT,
                           process_group=0)
        if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"preview encode failed: {r.stderr.strip()[-300:]}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def preview_path(sidecars: Path) -> Path:
    return sidecars / PREVIEW_NAME
