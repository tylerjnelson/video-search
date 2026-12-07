"""ffprobe: container and stream metadata."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


class ProbeError(Exception):
    pass


@dataclass
class ProbeInfo:
    duration: float
    fps: float | None
    width: int | None
    height: int | None
    vcodec: str | None
    acodec: str | None


def run_ffprobe(path: Path, timeout: float = 60) -> dict:
    # Paths are always absolute, so a file name starting with "-" can't be read as an option.
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path.resolve()),
    ]
    try:
        # Own process group: Ctrl-C in the terminal stops the run, not this probe.
        out = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False,
                             process_group=0)
    except subprocess.TimeoutExpired as e:
        raise ProbeError(f"ffprobe timed out after {timeout}s") from e
    if out.returncode != 0:
        msg = out.stderr.decode("utf-8", "replace").strip() or f"exit code {out.returncode}"
        raise ProbeError(f"ffprobe failed: {msg}")
    return json.loads(out.stdout)


def _rate(value: str | None) -> float | None:
    if not value or value in ("0/0", "0"):
        return None
    num, _, den = value.partition("/")
    try:
        r = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return r if r > 0 else None


def _float(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                return int(side["rotation"]) % 360
            except (TypeError, ValueError):
                pass
    return 0


def parse_probe(data: dict) -> ProbeInfo:
    streams = data.get("streams") or []
    video = next(
        (
            s for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise ProbeError("no video stream")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = _float((data.get("format") or {}).get("duration")) or _float(video.get("duration"))
    if duration is None:
        raise ProbeError("unknown duration")

    width, height = video.get("width"), video.get("height")
    if _rotation(video) in (90, 270):
        width, height = height, width

    return ProbeInfo(
        duration=duration,
        fps=_rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate")),
        width=width,
        height=height,
        vcodec=video.get("codec_name"),
        acodec=audio.get("codec_name") if audio else None,
    )


def probe(path: Path) -> tuple[ProbeInfo, dict]:
    raw = run_ffprobe(path)
    return parse_probe(raw), raw


def as_dict(info: ProbeInfo) -> dict:
    return asdict(info)
