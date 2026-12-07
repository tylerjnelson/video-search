"""Clip segmentation: split a video into the clips that get indexed.

Rules (see spec/architecture.md, "Clip segmentation rules"):
- A file up to `WHOLE_FILE_MAX` seconds is one clip; no shot detection.
- Longer files start from detected shots. Shots shorter than `MIN_CLIP` are
  merged into a neighbour. Pieces longer than `MAX_CLIP` are split at the
  transcript sentence end closest to `SPLIT_TARGET` within the
  `SPLIT_WINDOW`, or at `SPLIT_TARGET` when no sentence ends there. Videos
  with few cuts therefore fall back to transcript-based splitting.
- Clips overlap by `OVERLAP` seconds on each side of an inner boundary, so
  speech near a cut is in both clips.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .fsutil import read_json

log = logging.getLogger(__name__)

WHOLE_FILE_MAX = 60.0
MIN_CLIP = 15.0
MAX_CLIP = 60.0
SPLIT_WINDOW = (30.0, 45.0)  # seconds from the start of the piece being split
SPLIT_TARGET = 40.0
OVERLAP = 1.0

_SENTENCE_END = (".", "?", "!", "…", "。", "？", "！")


@dataclass(frozen=True)
class Clip:
    start: float
    end: float


def detect_shots(path: Path) -> list[float]:
    """Return shot-cut times in seconds (excluding 0), using PySceneDetect."""
    from scenedetect import AdaptiveDetector, SceneManager, open_video

    video = open_video(str(path), backend="opencv")
    manager = SceneManager()
    manager.auto_downscale = True
    manager.add_detector(AdaptiveDetector())
    manager.detect_scenes(video, show_progress=False)
    return [scene[0].seconds for scene in manager.get_scene_list()[1:]]


def sentence_ends(transcript_json: Path) -> list[float]:
    """Times where a transcript sentence ends; every segment end if none look final."""
    if not transcript_json.exists():
        return []
    segments = read_json(transcript_json).get("segments") or []
    ends = [s["end"] for s in segments if s.get("text", "").rstrip().endswith(_SENTENCE_END)]
    return ends or [s["end"] for s in segments]


def _merge_short(bounds: list[float]) -> list[float]:
    """Drop inner boundaries until every piece is at least MIN_CLIP long (where possible)."""
    bounds = list(bounds)
    i = 1
    while len(bounds) > 2 and i < len(bounds):
        if bounds[i] - bounds[i - 1] >= MIN_CLIP:
            i += 1
            continue
        # Piece (i-1, i) is too short: remove the boundary on the side with the
        # shorter neighbour, so it joins that neighbour.
        if i == len(bounds) - 1:
            del bounds[i - 1]  # last piece: join the previous one
        elif i == 1:
            del bounds[i]  # first piece: join the next one
        else:
            prev_len = bounds[i - 1] - bounds[i - 2]
            next_len = bounds[i + 1] - bounds[i]
            if prev_len <= next_len:
                del bounds[i - 1]
                i -= 1
            else:
                del bounds[i]
        i = max(i, 1)
    return bounds


def _split_long(start: float, end: float, sentences: list[float]) -> list[float]:
    """Inner split points that bring (start, end) down to MAX_CLIP or less."""
    points = []
    while end - start > MAX_CLIP:
        lo, hi = start + SPLIT_WINDOW[0], start + SPLIT_WINDOW[1]
        target = start + SPLIT_TARGET
        near = [t for t in sentences if lo <= t <= hi]
        cut = min(near, key=lambda t: abs(t - target)) if near else target
        points.append(cut)
        start = cut
    return points


def plan_clips(duration: float, cuts: list[float], sentences: list[float] | None = None) -> list[Clip]:
    """Turn shot cuts and sentence ends into clip ranges (pure; no I/O)."""
    if duration <= WHOLE_FILE_MAX:
        return [Clip(0.0, duration)]
    inner = sorted({round(t, 3) for t in cuts if 0 < t < duration})
    bounds = _merge_short([0.0, *inner, duration])

    split: list[float] = [bounds[0]]
    for a, b in zip(bounds, bounds[1:]):
        split.extend(_split_long(a, b, sentences or []))
        split.append(b)

    clips = []
    for i, (a, b) in enumerate(zip(split, split[1:])):
        s = a if i == 0 else max(0.0, a - OVERLAP)
        e = b if i == len(split) - 2 else min(duration, b + OVERLAP)
        clips.append(Clip(round(s, 3), round(e, 3)))
    return clips
